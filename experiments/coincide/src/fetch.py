import concurrent.futures as cf,hashlib,json,os,subprocess,time,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
def get(url,dst,size,digest=None,git_hash=None):
 dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists() and dst.stat().st_size==size and dst.with_suffix(dst.suffix+'.verified').exists():return
 part=dst.with_suffix(dst.suffix+'.part')
 for i in range(5):
  u=url+('?download=true&' if '?' not in url else '&')+'ck='+str(time.time_ns())
  cp=subprocess.run(['curl','-fsSL','--connect-timeout','12','--speed-limit','8192','--speed-time','30','--retry','2','-C','-','-o',str(part),u])
  if cp.returncode and (not part.exists() or part.stat().st_size!=size):continue
  with part.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  if part.stat().st_size!=size or digest and h!=digest:part.unlink();continue
  if git_hash:assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+part.read_bytes()).hexdigest()==git_hash
  part.replace(dst);dst.with_suffix(dst.suffix+'.verified').write_text(h);print('verified',dst.name,size,flush=True);return
 raise RuntimeError(url)
def model(repo,tag,rev=None):
 u=f'https://hf-mirror.com/api/models/{repo}'+(f'/revision/{rev}' if rev else '')+'?blobs=true'
 meta=json.loads(subprocess.check_output(['curl','-fsSL','--retry','4',u]))
 (root/'configs'/(tag+'.json')).write_text(json.dumps(meta))
 def get_entry(x):
  name=x['rfilename']
  if '/' in name or name.startswith('.') or name.endswith(('.md','.bin','.bin.index.json','.h5','.msgpack')):return
  d=x.get('lfs',{}).get('sha256'); get(f"https://hf-mirror.com/{repo}/resolve/{meta['sha']}/{name}",root/'models'/tag/name,x['size'],d,None if d else x.get('blobId'))
 with cf.ThreadPoolExecutor(4) as pool:list(pool.map(get_entry,sorted(meta['siblings'],key=lambda x:x['size'])))
def shard(pair):
 idx,x=pair
 if not np.any(flags[str(idx)]):return
 repo,rev=sources[x['pool']]
 get(f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{x['shard_path']}",root/'raw'/f'{idx:02}.parquet',x['size'],x['sha256'])
if __name__=='__main__':
 if sys.argv[1]=='models':
  with cf.ThreadPoolExecutor(3) as pool:
   fs=[pool.submit(model,*v) for v in [('bczhou/TinyLLaVA-2.0B','reference','ce2d6afe3749d5623dc0ac62f2d760527482d45d'),('bczhou/TinyLLaVA-2.0B-SigLIP','vision','5e462ef0248c232e7a68486da1fb6c2371f994d2'),('Qwen/Qwen3-VL-8B-Instruct','target','0c351dd01ed87e9c1b53cbc748cba10e6187ff3b')]]
   for f in cf.as_completed(fs):f.result()
 else:
  sources=json.loads((root/'manifests/sources.json').read_bytes()); flags=dict(np.load(root/'manifests/pool.npz'))
  with cf.ThreadPoolExecutor(12) as pool:list(pool.map(shard,enumerate(json.loads((root/'manifests/shards.json').read_bytes()))))
