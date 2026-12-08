"""Fetch only the ISVGEN PNG members from the pinned public ZIP; verify CRC."""
import concurrent.futures,io,json,struct,time,threading,zipfile,zlib,tempfile
from pathlib import Path
import requests
P=Path('/storage/zjs/res/selection_v2/evaluation/vinci_table3_20261122')
S=P/'sources'; D=P/'inputs/svg';D.mkdir(exist_ok=True,parents=True)
u='https://huggingface.co/datasets/lili24/UniSVG/resolve/'+json.loads((S/'unisvg.json').read_text())['sha']+'/png.zip'
size=next(x['size'] for x in json.loads((S/'svg-tree.json').read_text()) if x['path']=='png.zip')
local=threading.local()
def get(a,b):
 if not hasattr(local,'s'):
  local.s=requests.Session();local.s.trust_env=False
 for attempt in range(5):
  try:
   with local.s.get(u+f'?slice={a}_{b}',headers={'Range':f'bytes={a}-{b}'},timeout=60,stream=True) as r:
    assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{size}', r.status_code
    data=r.content;assert len(data)==b-a+1;return data
  except Exception:
   if attempt==4:raise
   time.sleep(2**attempt)
def run():
 end=get(size-22,size-1);assert end[:4]==b'PK\x05\x06'
 start=struct.unpack_from('<I',end,16)[0]
 # handle Zip64 central directory when total entry count exceeds 65535.
 if start==0xffffffff:raise RuntimeError('ZIP64 offset requires manual verification')
 with tempfile.TemporaryFile() as f:
  f.seek(start);f.write(get(start,size-1));f.flush()
  with zipfile.ZipFile(f) as z: members={Path(x.filename).name:x for x in z.infolist() if x.filename.endswith('.png')}
 rows=[r for r in json.loads((S/'svg-test.json').read_text()) if r['type']=='ISVGEN']
 def one(r):
  name=Path(r['image_path']).name;x=members[name];p=D/name
  if p.exists() and zlib.crc32(p.read_bytes())==x.CRC:return
  buf=get(x.header_offset,min(size-1,x.header_offset+x.compress_size+1024)); assert buf[:4]==b'PK\x03\x04'
  n,m=struct.unpack_from('<HH',buf,26);off=30+n+m;data=buf[off:off+x.compress_size]
  if x.compress_type==8:data=zlib.decompress(data,-15)
  else:assert x.compress_type==0
  assert len(data)==x.file_size and zlib.crc32(data)==x.CRC and data.startswith(b'\x89PNG')
  p.with_suffix('.tmp').write_bytes(data);p.with_suffix('.tmp').replace(p)
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
  for i,_ in enumerate(ex.map(one,{r['image_path']:r for r in rows}.values())):
   if i%100==0:print('fetched',i+1,flush=True)
if __name__=='__main__':run()
