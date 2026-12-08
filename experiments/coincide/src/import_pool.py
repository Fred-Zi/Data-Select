"""Recover pinned native source coordinates from the validated visual train keys."""
import gzip, hashlib, json, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
old=Path(sys.argv[1])
sources={'janus':['QiushiSun/JanusCode-800K','85d0a762853d98ddeca92e2de64189063809c010'],'vinci':['DocTron-Hub/VinciCoder-1.6M-SFT','974a038fb6f695e7a935112d4df430926fc468b3']}
train={}
with gzip.open(old/'scores/global.jsonl.gz','rt') as f:
 for line in f:
  r=json.loads(line); key=bytes.fromhex(r['record_key']);assert key not in train;train[key]=r['pool']
dev={bytes.fromhex(p.stem) for p in (old/'logs/dev_base/mixed').glob('*.json') if len(p.stem)==64}
assert len(dev)==64 and not dev.intersection(train) and len(train)==1977834
shards=json.loads((root/'manifests/shards.json').read_bytes())
import numpy as np
indexes={}
for idx,s in enumerate(shards):
 repo,rev=sources[s['pool']];prefix=json.dumps([repo,rev,s['shard_path']],separators=(',',':')).encode()[:-1]+b','
 flags=np.zeros(s['nrows'],dtype=np.uint8)
 for i in range(s['nrows']):
  key=hashlib.sha256(prefix+str(i).encode()+b']').digest()
  pool=train.pop(key,None)
  if pool:assert s['pool']==pool;flags[i]=1
  elif key in dev:flags[i]=2;dev.remove(key)
 indexes[str(idx)]=flags
assert not train and not dev
np.savez_compressed(root/'manifests/pool.npz',**indexes)
(root/'manifests/sources.json').write_text(json.dumps(sources))
print('1977834 train; 64 original dev; mapped by native shard and row')
