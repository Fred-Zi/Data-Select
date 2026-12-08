import json,sqlite3,hashlib,heapq,collections
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
BASE=D.parent/'focus_mid17_20_20261113'
M=Path('/storage/zjs/data/manifests/training_focus_mid17_20_20261113')
DB='/storage/zjs/data/manifests/global_v2/frozen_20261030/split.sqlite'
def h(s):return hashlib.sha256(str(s).encode()).hexdigest()
def put(name,x):
 p=D/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False));t.replace(p)
def main():
 c=sqlite3.connect('file:'+DB+'?mode=ro',uri=True)
 arms={}
 for arm in ['top','bottom']:
  m=json.loads((M/f'vinci_focus_{arm}_mid17_20.json').read_text());p=Path(m['ids'])
  assert hashlib.sha256(p.read_bytes()).hexdigest()==m['ids_sha256']
  arms[arm]=set(map(int,np.load(p)));assert len(arms[arm])==132884
 ids=sorted(set.union(*arms.values()));assert len(ids)==187308
 # Membership bits: top 1, bottom 2, both 3.
 put('ppl.json',[[i,int(i in arms['top'])+2*int(i in arms['bottom'])] for i in ids])
 bins=collections.defaultdict(list);scanned=0
 for f in sorted((BASE/'scores').glob('*.json')):
  for r in json.loads(f.read_bytes())['rows']:
   i=int(r['id']);k=-int(h(f'42:panel:{i}'),16);b=bins[r['task']]
   entry=(k,i,f.stem,r['focus'],r['grid'],r['query'])
   if len(b)<2000:heapq.heappush(b,entry)
   elif k>b[0][0]:heapq.heapreplace(b,entry)
   scanned+=1
 assert scanned==544233 and len(bins)==3
 panel=[]
 for task,b in bins.items():
  assert len(b)==2000
  for _,i,chunk,focus,grid,q in sorted(b):
   (g,)=c.execute('select group_id from samples where id=?',(i,)).fetchone();assert g is not None
   m=np.load(BASE/'chunks'/(chunk+'.npz'))
   with m:t=m[str(i)]
   assert list(t.shape)==grid
   y,x=np.indices(t.shape);s=t.sum();cx=((x+.5)*t).sum()/s/grid[1]-.5;cy=((y+.5)*t).sum()/s/grid[0]-.5
   panel.append(dict(id=i,task=task,chunk=chunk,focus=focus,grid=grid,query=q,group=g,split=['dev','confirm'][int(h(f'42:split:{g}'),16)%2],area=float(t.mean()),radius=float(np.hypot(cx,cy)),arm=int(i in arms['top'])+2*int(i in arms['bottom'])))
 put('panel.json',panel)
 put('ready.json',dict(pool=scanned,panel=len(panel),top=132884,bottom=132884,shared=78460,unique=len(ids),panel_groups=dict(collections.Counter(r['task']+':'+r['split'] for r in panel)),hashes={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['panel.json','ppl.json']}))
if __name__=='__main__':main()
