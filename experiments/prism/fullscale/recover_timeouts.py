"""Resume exhausted network-timeout shards using bounded HTTP range reads.

The original, running ingestion implementation and execution lock are untouched.
Only its HTTP transport is wrapped; native parsing, keys and SQLite commits reuse
the locked worker. Run this sidecar only for its recorded exhausted shard list.
"""
import os
import argparse,contextlib,fcntl,hashlib,io,json,pathlib,sys,time
import fsspec
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))

ORIGINAL_OPEN=fsspec.open
BLOCK=8*2**20
FAILED=['plot2code_diagram.parquet','web2html_2.parquet','chart2code_refine.parquet']


class SegmentedReader(io.RawIOBase):
    def __init__(self,stream):
        super().__init__();self.stream=stream;self.size=stream.size
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.stream.tell()
    def seek(self,offset,whence=0):return self.stream.seek(offset,whence)
    def read(self,size=-1):
        if size is None or size<0:size=self.size-self.tell()
        chunks=[];remaining=size
        while remaining:
            pos=self.tell();n=min(BLOCK,remaining)
            for attempt in range(3):
                try:
                    self.stream.seek(pos);chunk=self.stream.read(n);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2*(attempt+1))
            if not chunk:break
            chunks.append(chunk);remaining-=len(chunk)
        return b''.join(chunks)
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)


@contextlib.contextmanager
def chunked_open(*args,**kwargs):
    # Disable fsspec read-ahead so a bounded read also bounds the HTTP Range.
    kwargs.update(block_size=BLOCK,cache_type='none',timeout=180)
    with ORIGINAL_OPEN(*args,**kwargs) as stream:
        wrapped=SegmentedReader(stream)
        try:yield wrapped
        finally:wrapped.close()


def validate():
    import ingest
    import pyarrow.parquet as pq
    # Real public bytes, including a read longer than the bounded chunk size.
    spec=ingest.LOCK['VinciCoder'];obj=next(o for s,o in ingest.tasks() if o['path']==FAILED[0])
    url=f"https://hf-mirror.com/datasets/{spec['repo']}/resolve/{spec['revision']}/{obj['path']}"
    with ORIGINAL_OPEN(url,block_size=BLOCK,client_kwargs={'trust_env':True},timeout=180) as raw:
        expected=raw.read(BLOCK+4096)
    with chunked_open(url,client_kwargs={'trust_env':True}) as stream:
        actual=stream.read(BLOCK+4096);assert actual==expected
        stream.seek(0);metadata=pq.ParquetFile(stream).metadata
        assert stream.size==obj['size']
        footer=next(json.loads(p.read_text()) for p in (ingest.ROOT/'logs/fullscale/footers').glob('*.json')
                    if json.loads(p.read_text())['shard']==obj['path'])
        assert metadata.num_rows==footer['rows']
    proof={'status':'PASS','public_shard':obj['path'],'revision':spec['revision'],
           'compared_bytes':len(actual),'sha256':hashlib.sha256(actual).hexdigest(),
           'metadata_rows':metadata.num_rows,'range_limit_bytes':BLOCK,'CUDA_VISIBLE_DEVICES':''}
    ingest.dump(ingest.ROOT/'logs/fullscale/recovery_transport_validation.json',proof)
    print(json.dumps(proof),flush=True)


def main():
    global ingest
    import ingest
    ap=argparse.ArgumentParser();ap.add_argument('--validate-only',action='store_true');a=ap.parse_args()
    if a.validate_only:validate();return
    lease=(ingest.OUT/'recovery.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fsspec.open=chunked_open
    result=[]
    for source,obj in ingest.tasks():
        if source!='VinciCoder' or obj['path'] not in FAILED:continue
        shard_lease=(ingest.OUT/(ingest.basename(source,obj)+'.recovery.lock')).open('a')
        fcntl.flock(shard_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=ingest.retry_worker((source,obj),0);result.append(state);shard_lease.close()
    ingest.dump(ingest.ROOT/'logs/fullscale/recovery_summary.json',{'shards':result,'complete':all(x.get('complete') for x in result)})
    if not all(x.get('complete') for x in result):raise SystemExit(2)


if __name__=='__main__':main()
