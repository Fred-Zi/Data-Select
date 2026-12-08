"""CPU-only real-vector check of transfer, densities and exact MMD at 10%."""
import json
from pathlib import Path
import numpy as np
from layout import R,key
rng=np.random.RandomState(42);files=sorted((R/'features').glob('*.npz'))
pick=rng.choice(len(files),40,replace=False);coords=[];features=[]
for idx in pick:
 f=files[idx];i=int(f.name.split('-')[0])
 with np.load(f) as b:
  j=rng.randint(len(b['rows']));coords.append(key(i,b['rows'][j]));features.append(b['features'][j].astype(np.float64))
x=np.array(features);assert len(set(coords))==40
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-15)
c=norm(x[:4])
for _ in range(50):
 labels=(x@c.T).argmax(1);c=norm(np.stack([x[labels==j].mean(0) for j in range(4)]))
lang=norm(c.reshape(4,5,4096)[:,:,2048:].reshape(4,-1));sim=lang@lang.T
valid=sim<=.9;transfer=np.where(valid,sim,0).sum(1)/valid.sum(1).clip(min=1)
ids=[np.where(labels==j)[0] for j in range(4)];mat=[]
for I in ids:
 z=x[I];n=(z*z).sum(1);mat.append(np.exp(-.5*np.maximum(n[:,None]+n[None,:]-2*z@z.T,0)))
v=transfer/np.array([m.mean() for m in mat]);order=np.lexsort((np.arange(4),-v));w=np.exp((v[order]-v.max())/.1);budget=np.zeros(4,int);rem=4
for a,j in enumerate(order):budget[j]=min(len(ids[j]),round(rem*w[a]/w[a:].sum()));rem-=budget[j]
for j in order:
 n=min(rem,len(ids[j])-budget[j]);budget[j]+=n;rem-=n
out=[]
for j,k in enumerate(budget):
 m=mat[j];chosen=[];means=m.mean(0);running=np.zeros(len(m))
 for n in range(1,k+1):
  cand=[i for i in range(len(m)) if i not in chosen]
  def explicit(i):
   I=chosen+[i];return m.mean()+m[np.ix_(I,I)].mean()-2*m[:,I].mean()
  a=min(cand,key=explicit);b=min(cand,key=lambda i:running[i]-n*means[i]);assert a==b
  chosen.append(a);running+=m[a]
 out.extend(coords[ids[j][i]] for i in chosen)
assert len(set(out))==4
(R/'logs/real_selection_check.json').write_text(json.dumps(dict(n=40,k=4,clusters=4,budget=budget.tolist(),sample_ids=coords,selected=out)))
