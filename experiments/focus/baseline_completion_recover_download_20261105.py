"""Resume the task-owned sequential prefix using verified HTTP byte ranges.

No change to model, revision, or final official SHA256. No credentials logged.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import requests
from filelock import FileLock
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
SIZE=10158382892
SHA='db71bd27925917762c506c1b8a08e191d236e5586b5cd99f77d11aced578ec34'
REV='743c27bd53dfe508a0ade0f50698f99b39d03bec'
CACHE=Path('/storage/zjs/hf_home/hub/models--laion--CLIP-ViT-bigG-14-laion2B-39B-b160k')
URL=f'https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/resolve/{REV}/open_clip_model.safetensors'


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert shutil.disk_usage(OUT).free>32*2**30
    plan=json.loads((OUT/'download_recovery_plan.json').read_text())
    target=Path(plan['partial']);prefix=plan['prefix_bytes']
    lock=Path('/storage/zjs/hf_home/hub/.locks/models--laion--CLIP-ViT-bigG-14-laion2B-39B-b160k')/(SHA+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=60):
        fd=os.open(target,os.O_RDWR)
        done_path=OUT/'download_recovery_progress.json'
        done=json.loads(done_path.read_text()).get('completed',[]) if done_path.exists() else []
        completed={r['start']:r for r in done}
        # Partial file may grow sparsely; progress metadata, not file length, is authoritative.
        os.ftruncate(fd,SIZE)
        parts=OUT/'http_parts';parts.mkdir(exist_ok=True)
        def fetch(pair):
            start,end=pair
            if start in completed:
                assert completed[start]['end']==end
                return completed[start]
            path=parts/f'{start}-{end}.part'
            tick=time.time()
            for attempt in range(5):
                try:
                    if not path.exists() or path.stat().st_size!=end-start+1:
                        with requests.get(URL+f'?resume_part={start}',headers={'Range':f'bytes={start}-{end}'},
                            stream=True,timeout=(15,45)) as response:
                            assert response.status_code==206, f'HTTP status {response.status_code}'
                            assert response.headers.get('Content-Range')==f'bytes {start}-{end}/{SIZE}', 'Incorrect HTTP byte range'
                            count=0
                            with path.open('wb') as dest:
                                for block in response.iter_content(256*1024):
                                    dest.write(block);count+=len(block)
                                    assert count<=end-start+1
                            assert count==end-start+1,'Incomplete HTTP range'
                    digest=hashlib.sha256()
                    with path.open('rb') as source:
                        position=start
                        while block:=source.read(2**20):
                            digest.update(block)
                            offset=0
                            while offset<len(block):
                                offset+=os.pwrite(fd,block[offset:],position+offset)
                            position+=len(block)
                    return dict(start=start,end=end,bytes=end-start+1,sha256=digest.hexdigest(),seconds=time.time()-tick)
                except Exception as exc:
                    print(json.dumps(dict(stage='range_retry',start=start,attempt=attempt+1,error=type(exc).__name__)),flush=True)
                    if attempt==4:raise
                    time.sleep(min(2**attempt,8))
        ranges=[(s,min(s+32*2**20,SIZE)-1) for s in range(prefix,SIZE,32*2**20)]
        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                futures=[pool.submit(fetch,pair) for pair in ranges]
                for future in as_completed(futures):
                    row=future.result();completed[row['start']]=row
                    got=prefix+sum(r['bytes'] for r in completed.values())
                    atomic_json(done_path,dict(state='downloading',completed=list(completed.values()),bytes_completed=got,total_bytes=SIZE,workers=16))
                    print(json.dumps(dict(stage='range_complete',completed=len(completed),total=len(ranges),bytes_completed=got,**row)),flush=True)
            os.fsync(fd)
        finally:os.close(fd)
        assert prefix+sum(r['bytes'] for r in completed.values())==SIZE
        digest=hashlib.sha256()
        with target.open('rb') as source:
            while block:=source.read(16*2**20):digest.update(block)
        assert digest.hexdigest()==SHA, 'Full official SHA256 mismatch: do not use this checkpoint'
        final=CACHE/'blobs'/SHA
        target.replace(final)
        snapshot=CACHE/'snapshots'/REV
        destination=snapshot/'open_clip_model.safetensors'
        if not destination.exists():os.symlink(os.path.relpath(final,snapshot),destination)
        # Only remove the exact abandoned temporary name owned by the interrupted job.
        old=Path(plan['original_partial'])
        if old.exists() and old.stat().st_ino==final.stat().st_ino:old.unlink()
        info=dict(repo='laion/CLIP-ViT-bigG-14-laion2B-39B-b160k',revision=REV,path=str(snapshot),sha256=SHA,
            transport='retained Xet sequential prefix plus HTTP Range16, full official SHA256 verified')
        atomic_json(OUT/'clip_download.json',info)
        atomic_json(OUT/'download.json',dict(state='completed',models=dict(clip=info,reward=json.loads((OUT/'reward_download.json').read_text())),
            recovery=dict(prefix_bytes=prefix,http_bytes=SIZE-prefix,full_sha256_verified=True),vendor=str(OUT/'vendor')))


if __name__=='__main__':main()
