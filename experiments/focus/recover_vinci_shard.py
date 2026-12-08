"""Restore a shortened local shard from the pinned original, without overwriting it.

The source parquet is range-downloaded with resume and checked against LFS SHA256.
Every existing row and the two adjacent shard boundaries must match before the
replacement is made available through an explicit source override manifest.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request,urlopen

from runtime import atomic_json

ROOT=Path('/storage/zjs')
REV='974a038fb6f695e7a935112d4df430926fc468b3'
REPO='DocTron-Hub/VinciCoder-1.6M-SFT'
REPORT=ROOT/'res/selection_v2/reports/vinci_recovery.json'
DEST=ROOT/'data/selection_v2_repairs/vinci'


def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(8*1024*1024):h.update(data)
    return h.hexdigest()


def fetch_source():
    from huggingface_hub import HfApi
    meta=HfApi().dataset_info(REPO,revision=REV,files_metadata=True)
    info=next(s for s in meta.siblings if s.rfilename=='chart2code_refine.parquet')
    target=DEST/info.rfilename;expected=info.lfs.sha256;size=info.size
    if target.exists() and target.stat().st_size==size and digest_file(target)==expected:return target
    chunk_size=128*1024*1024
    partial=target.with_suffix('.parquet.partial');markers=DEST/'download_chunks';markers.mkdir(exist_ok=True)
    fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600)
    os.ftruncate(fd,size)
    def download(start):
        stop=min(size,start+chunk_size);done=markers/(str(start)+'.json')
        progress=markers/(str(start)+'.progress.json')
        if done.exists():
            d=json.loads(done.read_text());data=os.pread(fd,stop-start,start)
            if d['sha256']==hashlib.sha256(data).hexdigest():return
        for attempt in range(8):
            try:
                position=start;h=hashlib.sha256()
                if progress.exists():
                    previous=json.loads(progress.read_text());position=previous['position']
                    prefix=os.pread(fd,position-start,start)
                    if not start<=position<=stop or hashlib.sha256(prefix).hexdigest()!=previous['sha256']:
                        position=start
                    else:h.update(prefix)
                if position==stop:
                    atomic_json(done,dict(start=start,stop=stop,sha256=h.hexdigest()))
                    progress.unlink(missing_ok=True)
                    return
                host=('hf-mirror.com','huggingface.co')[attempt%2]
                url=f'https://{host}/datasets/{REPO}/resolve/{REV}/{info.rfilename}?range_start={position}&range_end={stop}&retry={attempt}&request_time={time.time_ns()}'
                request=Request(url,headers={'Range':f'bytes={position}-{stop-1}'})
                logged_position=position
                with urlopen(request,timeout=60) as response:
                    if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {position}-{stop-1}/'):
                        raise ValueError('Server did not honor exact byte range')
                    while data:=response.read(1024*1024):
                        if position+len(data)>stop:raise ValueError('Range response too long')
                        if shutil.disk_usage(DEST).free<100*1024**3:raise RuntimeError('Disk reserve reached')
                        os.pwrite(fd,data,position);h.update(data);position+=len(data)
                        if position-logged_position>=8*1024*1024:
                            atomic_json(progress,dict(position=position,sha256=h.hexdigest()));logged_position=position
                if position!=stop:raise ValueError('Range response incomplete')
                atomic_json(done,dict(start=start,stop=stop,sha256=h.hexdigest()))
                if progress.exists():progress.unlink()
                print('downloaded_range',start,stop,flush=True)
                atomic_json(REPORT,dict(state='downloading_pinned_source',revision=REV,
                    completed_chunks=len(list(markers.glob('*.json'))),total_chunks=(size+chunk_size-1)//chunk_size))
                return
            except Exception as exc:
                # Preserve verified prefix bytes even when a long range stalls.
                if 'position' in locals() and start<position<stop:
                    atomic_json(progress,dict(position=position,sha256=h.hexdigest()))
                print('range_retry',start,attempt,type(exc).__name__,str(exc)[:120],flush=True)
                if attempt==7:raise
                time.sleep(min(20,2**attempt))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(download,range(0,size,chunk_size)))
    finally:os.close(fd)
    if digest_file(partial)!=expected:raise ValueError('Pinned source checksum mismatch')
    partial.replace(target)
    atomic_json(DEST/'source.json',dict(repo=REPO,revision=REV,file=info.rfilename,sha256=expected,bytes=size))
    return target


def restore(source):
    import pyarrow as pa
    import pyarrow.parquet as pq
    local=ROOT/'data/VinciCoder-1.6M-SFT/train'
    name='data-00036-of-00160.arrow';old=local/name;dest=DEST/name
    # Pinned source order is recorded in dataset_info.json. Remote metadata for
    # preceding files was checked: chart2code_1=210137, chart2code_2=102510.
    global_start=36*9425;source_start=global_start-(210137+102510);count=9425
    def read_arrow(path):
        with pa.memory_map(str(path),'r') as f:return pa.ipc.open_stream(f).read_all()
    existing=read_arrow(old);left=read_arrow(local/'data-00035-of-00160.arrow').slice(9424,1)
    right=read_arrow(local/'data-00037-of-00160.arrow').slice(0,1)
    q=pq.ParquetFile(source);selected=[];offset=0
    for batch in q.iter_batches(batch_size=128):
        lo=max(0,source_start-1-offset);hi=min(len(batch),source_start+count+1-offset)
        if hi>lo:selected.append(batch.slice(lo,hi-lo))
        offset+=len(batch)
        if offset>=source_start+count+1:break
    whole=pa.Table.from_batches(selected);restored=whole.slice(1,count)
    for col in ('user_content','assistant_content','image'):
        if restored[col].slice(0,len(existing)).to_pylist()!=existing[col].to_pylist():
            raise ValueError('Existing prefix does not match pinned source: '+col)
        if whole[col].slice(0,1).to_pylist()!=left[col].to_pylist():raise ValueError('Left boundary mismatch: '+col)
        if whole[col].slice(count+1,1).to_pylist()!=right[col].to_pylist():raise ValueError('Right boundary mismatch: '+col)
    # Preserve local saved-dataset schema/column order for downstream readers.
    restored=restored.select(existing.column_names).cast(existing.schema)
    with pa.OSFile(str(dest)+'.partial','wb') as out:
        with pa.ipc.new_stream(out,existing.schema) as writer:writer.write_table(restored,max_chunksize=1000)
    Path(str(dest)+'.partial').replace(dest)
    atomic_json(ROOT/'data/manifests/vinci/source_overrides.json',
                {name:dict(original=str(old),replacement=str(dest),revision=REV,verified_prefix_rows=len(existing),
                           rows=count,sha256=digest_file(dest),reason='local_source_shortened')})
    atomic_json(REPORT,dict(state='restored_and_verified',revision=REV,old_rows=len(existing),
                restored_rows=count,added_rows=count-len(existing),original_preserved=str(old),replacement=str(dest),
                existing_prefix_verified=True,adjacent_boundaries_verified=True))
    print('restored_and_verified',count,flush=True)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    restore(fetch_source())


if __name__=='__main__':main()
