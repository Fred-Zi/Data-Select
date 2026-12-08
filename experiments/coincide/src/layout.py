import os,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
SHARDS=json.loads((R/'manifests/shards.json').read_bytes())
FLAGS=dict(np.load(R/'manifests/pool.npz'))
ROWS=[np.flatnonzero(FLAGS[str(i)]==1) for i in range(len(SHARDS))]
OFF=np.cumsum([0]+list(map(len,ROWS)))
N=int(OFF[-1]);K=N//10;D=20480
assert (N,K)==(1977834,197783)
MEM=Path('/dev/shm/coincide-13793')/'features.f16'
def build():
 MEM.parent.mkdir(exist_ok=True)
 if MEM.exists() and MEM.stat().st_size==N*D*2:return
 tmp=MEM.with_suffix('.part');out=np.memmap(tmp,mode='w+',dtype='float16',shape=(N,D));seen=np.zeros(N,dtype=bool)
 for f in sorted((R/'features').glob('*.npz')):
  i=int(f.name.split('-')[0]);block=np.load(f)
  rows=block['rows'];pos=np.searchsorted(ROWS[i],rows)
  assert np.array_equal(ROWS[i][pos],rows);pos+=OFF[i];assert not seen[pos].any()
  out[pos]=block['features'];seen[pos]=1
 assert seen.all();out.flush();del out;tmp.replace(MEM)
def mmap():return np.memmap(MEM,mode='r',dtype='float16',shape=(N,D))
def key(i,n):
 name=SHARDS[i]['pool'];repo,rev=json.loads((R/'manifests/sources.json').read_bytes())[name]
 return hashlib.sha256(json.dumps([repo,rev,SHARDS[i]['shard_path'],int(n)],separators=(',',':')).encode()).hexdigest()
