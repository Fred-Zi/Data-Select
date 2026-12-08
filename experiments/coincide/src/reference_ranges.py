from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,time,hashlib,os,shutil
R=Path(__file__).resolve().parents[1]
def fetch(tag):
 meta=json.loads((R/'configs'/(tag+'.json')).read_bytes());row=next(x for x in meta['siblings'] if x['rfilename']=='model.safetensors')
 size=row['size'];oid=row['lfs']['sha256'];dest=R/'models'/tag/row['rfilename'];ok=dest.with_suffix('.safetensors.verified');tmp=Path('/dev/shm/coincide-download')/tag;tmp.mkdir(parents=True,exist_ok=True)
 if ok.exists():return
 def part(i):
  a=i*33554432;b=min(size,a+33554432)-1;path=tmp/str(i)
  if path.exists() and path.stat().st_size==b-a+1:return path
  url=f"https://hf-mirror.com/{meta['id']}/resolve/{meta['sha']}/model.safetensors?r={a}-{b}"
  for _ in range(4):
   p=subprocess.run(['curl','-fsSL','--max-time','120','-r',f'{a}-{b}','-w','%{http_code}','-o',str(path),url],capture_output=True)
   if p.stdout==b'206' and path.stat().st_size==b-a+1:return path
  raise RuntimeError((a,b,p.stdout))
 with ThreadPoolExecutor(10) as pool:parts=list(pool.map(part,range((size+33554431)//33554432)))
 if not ok.exists():
  staged=dest.with_suffix('.ranged');h=hashlib.sha256()
  with staged.open('wb') as output:
   for p in parts:
    buf=p.read_bytes();h.update(buf);output.write(buf)
  assert h.hexdigest()==oid;staged.replace(dest);ok.write_text(oid)
 for p in parts:p.unlink()
 print(tag,'verified',oid,flush=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,['reference','vision']))
