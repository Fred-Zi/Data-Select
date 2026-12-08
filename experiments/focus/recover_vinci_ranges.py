"""Recover only the shortened shard's pinned Parquet pages, preserving all data.

Each downloaded range is checked and receipted. This does NOT claim a checksum
of the entire remote file. Existing prefix and adjacent original shards provide
independent checks of source order and byte-for-byte row fidelity.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.request import Request,urlopen

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image
from parquet_pages import page_header,decode_page
from recover_vinci_shard import ROOT,DEST,REV,REPO,digest_file
from runtime import atomic_json

CACHE=DEST/'range_recovery';REPORT=ROOT/'res/selection_v2/reports/vinci_range_recovery.json'
CHUNK=128*1024*1024


def available(offset,size):
    position=offset
    while position<offset+size:
        start=position//CHUNK*CHUNK
        marker=DEST/'download_chunks'/(str(start)+'.json')
        progress=DEST/'download_chunks'/(str(start)+'.progress.json')
        end=(start+CHUNK if marker.exists() else
             json.loads(progress.read_text())['position'] if progress.exists() else start)
        if end<=position:return False
        position=min(end,offset+size)
    return True


def read_range(offset,size):
    partial=DEST/'chart2code_refine.parquet.partial'
    if partial.exists() and available(offset,size):
        with partial.open('rb') as f:f.seek(offset);data=f.read(size)
        if len(data)==size:return data
    completed=DEST/'chart2code_refine.parquet'
    if completed.exists():
        with completed.open('rb') as f:f.seek(offset);return f.read(size)
    path=CACHE/f'{offset}-{size}.bin';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        data=path.read_bytes()
        if len(data)==size and hashlib.sha256(data).hexdigest()==json.loads(meta.read_text())['sha256']:return data
    if size>4*1024*1024:
        spans=[(p,min(4*1024*1024,offset+size-p)) for p in range(offset,offset+size,4*1024*1024)]
        with ThreadPoolExecutor(max_workers=8) as pool:return b''.join(pool.map(lambda s:read_range(*s),spans))
    for attempt in range(5):
        try:
            host=('hf-mirror.com','huggingface.co')[attempt%2]
            url=f'https://{host}/datasets/{REPO}/resolve/{REV}/chart2code_refine.parquet?repair_start={offset}&length={size}&nonce={time.time_ns()}'
            with urlopen(Request(url,headers={'Range':f'bytes={offset}-{offset+size-1}'}),timeout=20) as response:
                if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-{offset+size-1}/'):
                    raise ValueError('Unexpected range response')
                data=response.read(size+1)
            if len(data)!=size:raise ValueError('Truncated source range')
            path.write_bytes(data);atomic_json(meta,dict(offset=offset,bytes=size,sha256=hashlib.sha256(data).hexdigest(),revision=REV))
            return data
        except Exception as exc:
            print('range_retry',offset,size,attempt,type(exc).__name__,flush=True)
            if attempt==4:raise


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    source=f'datasets/{REPO}@{REV}/chart2code_refine.parquet'
    with HfFileSystem().open(source,'rb',cache_type='none') as f:metadata=pq.ParquetFile(f).metadata
    assert metadata.num_rows==100000 and metadata.num_row_groups==1
    column=metadata.row_group(0).column(2)
    assert column.path_in_schema=='image' and column.compression=='SNAPPY' and column.statistics.null_count==0
    start=36*9425-(210137+102510);count=9425;lower=start-1;upper=start+count+1
    offset=column.dictionary_page_offset;row=0;dictionary=None;images=[];page_receipts=[]
    while row<upper:
        header,header_size=page_header(read_range(offset,4096));body=offset+header_size
        if header[1]==2:
            dictionary_location=(header,body)
        elif header[1]==0:
            n=header[5][1]
            if row+n>lower and row<upper:
                if header[5][2] in (2,8) and dictionary is None:
                    dh,dp=dictionary_location;dictionary=decode_page(dh,read_range(dp,dh[3]))
                compressed=read_range(body,header[3]);values=decode_page(header,compressed,dictionary)
                assert len(values)==n
                lo=max(0,lower-row);hi=min(n,upper-row);images.extend(values[lo:hi])
                page_receipts.append(dict(offset=body,bytes=header[3],sha256=hashlib.sha256(compressed).hexdigest(),first_row=row,rows=n))
                print('recovered_image_page',row,n,len(images),flush=True)
            row+=n
        else:raise ValueError('Unsupported source page type')
        offset=body+header[3]
        atomic_json(REPORT,dict(state='recovering_pinned_pages',scanned_rows=row,recovered_images=len(images),expected_images=count+2))
    assert len(images)==count+2
    # Text columns are already present in the verified prefix of the persistent
    # download. Supply the genuine footer metadata without touching sparse bytes.
    for i in (0,1):
        c=metadata.row_group(0).column(i)
        begin=c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        if not available(begin,c.total_compressed_size):raise ValueError('Text-column byte ranges are not complete')
    partial=DEST/'chart2code_refine.parquet.partial'
    local_source=partial if partial.exists() else DEST/'chart2code_refine.parquet'
    text=pq.ParquetFile(local_source,metadata=metadata).read(columns=['user_content','assistant_content']).slice(lower,count+2)
    whole=text.append_column('image',pa.array(images,type=pa.binary()))
    restored=whole.slice(1,count)
    local=ROOT/'data/VinciCoder-1.6M-SFT/train';name='data-00036-of-00160.arrow'
    def arrow(path):
        with pa.memory_map(str(path),'r') as f:return pa.ipc.open_stream(f).read_all()
    old=arrow(local/name);left=arrow(local/'data-00035-of-00160.arrow').slice(9424,1);right=arrow(local/'data-00037-of-00160.arrow').slice(0,1)
    for field in old.column_names:
        assert restored[field].slice(0,len(old)).to_pylist()==old[field].to_pylist(),('prefix',field)
        assert whole[field].slice(0,1).to_pylist()==left[field].to_pylist(),('left_boundary',field)
        assert whole[field].slice(count+1,1).to_pylist()==right[field].to_pylist(),('right_boundary',field)
    formats=Counter()
    for image in images:
        with Image.open(io.BytesIO(image)) as im:formats[im.format]+=1;im.verify()
    restored=restored.select(old.column_names).cast(old.schema);destination=CACHE/name
    with pa.OSFile(str(destination)+'.partial','wb') as f:
        with pa.ipc.new_stream(f,old.schema) as writer:writer.write_table(restored,max_chunksize=1000)
    Path(str(destination)+'.partial').replace(destination)
    report=dict(state='restored_from_pinned_ranges_verified',revision=REV,source_repo=REPO,
                original_preserved=str(local/name),replacement=str(destination),old_rows=len(old),restored_rows=count,
                added_rows=count-len(old),existing_prefix_verified=True,adjacent_boundaries_verified=True,
                all_images_container_verified=True,image_formats=dict(formats),whole_remote_file_sha256_verified=False,
                replacement_sha256=digest_file(destination),image_page_receipts=page_receipts)
    atomic_json(ROOT/'data/manifests/vinci/source_overrides.json',
                {name:dict(original=str(local/name),replacement=str(destination),revision=REV,verified_prefix_rows=len(old),
                           rows=count,sha256=report['replacement_sha256'],reason='local_source_shortened',verification_report=str(REPORT))})
    atomic_json(REPORT,report)
    print('restored_and_verified',count,flush=True)


if __name__=='__main__':main()
