import concurrent.futures,hashlib,json,os,time
from pathlib import Path
import requests
from run import S,reserve,rd
def fetch(t):
 url,p=t;reserve();p.parent.mkdir(parents=True,exist_ok=True)
 sess=requests.Session();sess.trust_env=False
 def request(url,**kw):
  for i in range(5):
   try:
    r=sess.get(url,timeout=120,**kw);r.raise_for_status();return r
   except requests.RequestException:
    if i==4:raise
    time.sleep(1+i)
 if p.is_file():return
 if p.suffix not in ('.pth','.bin'):
  p.write_bytes(request(url).content);return
 probe=request(url+'?slice=0',headers={'Range':'bytes=0-0'},stream=True)
 if probe.status_code!=206:
  with p.with_suffix('.part').open('wb') as f:
   for b in probe.iter_content(1<<20):reserve();f.write(b)
  assert p.with_suffix('.part').stat().st_size==int(probe.headers['Content-Length'])
 else:
  n=int(probe.headers['Content-Range'].split('/')[-1]);probe.close();tmp=p.with_suffix('.part')
  with tmp.open('wb') as f:f.truncate(n)
  def part(a):
   b=min(a+(4<<20),n)-1
   r=request(url+f'?slice={a}-{b}',headers={'Range':f'bytes={a}-{b}'})
   assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{n}' and len(r.content)==b-a+1
   reserve()
   with tmp.open('r+b') as f:f.seek(a);f.write(r.content)
  with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(part,range(0,n,4<<20)))
 if p.suffix=='.pth':
  assert hashlib.file_digest(p.with_suffix('.part').open('rb'),'sha256').hexdigest().startswith('7be5be79')
 else:
  meta=request('https://huggingface.co/api/models/openai/clip-vit-large-patch14-336/tree/'+rd(S/'svg-clip.json')['sha']).json();oid=next(x['lfs']['oid'] for x in meta if x['path']==p.name)
  assert hashlib.file_digest(p.with_suffix('.part').open('rb'),'sha256').hexdigest()==oid
 p.with_suffix('.part').replace(p)
if __name__=='__main__':
 j=rd(S/'svg-clip.json')
 base='https://huggingface.co/openai/clip-vit-large-patch14-336/resolve/'+j['sha']+'/'
 jobs=[(base+x['rfilename'],S/'clip336'/x['rfilename']) for x in j['siblings'] if x['rfilename'].endswith(('.json','.txt','.bin'))]
 jobs.append(('https://download.pytorch.org/models/alexnet-owt-7be5be79.pth',S/'torch/hub/checkpoints/alexnet-owt-7be5be79.pth'))
 with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,jobs))
