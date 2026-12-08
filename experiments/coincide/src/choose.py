"""Official mean cosine transfer, Gaussian density and greedy MMD."""
import os,json,gzip
from datetime import timedelta
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from layout import R,N,K,D,SHARDS,OFF,ROWS,build,mmap
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',timeout=timedelta(hours=8));root=R/'clusters'
if rank==0:build()
dist.barrier();data=mmap();labels=np.load(root/'labels.npy');order=np.argsort(labels,kind='stable');groups=np.split(order,np.cumsum(np.bincount(labels,minlength=10000))[:-1]);sizes=np.array(list(map(len,groups)))
cs=F.normalize(torch.from_numpy(np.load(root/'centroids.npy')).cuda().reshape(10000,5,4096)[:,:,2048:].reshape(10000,-1))
live=torch.tensor(sizes>0,device='cuda');similarity=cs@cs.T
valid=(similarity<=.9)&live[None];transfer=(similarity.masked_fill(~valid,0).sum(1)/valid.sum(1).clamp_min(1)).double().cpu().numpy()
del cs,similarity,valid
def kernel(u,v):
 return torch.exp(-.5*(u.square().sum(1)[:,None]+v.square().sum(1)[None]-2*(u@v.T)).clamp_min(0))
def stats(ids):
 x=torch.from_numpy(data[ids]).cuda().double();n=len(ids)
 if n<=3500:
  mat=kernel(x,x);return x,mat.mean(1),mat
 means=torch.empty(n,device='cuda',dtype=torch.float64)
 for off in range(0,n,256):means[off:off+256]=kernel(x[off:off+256],x).mean(1)
 return x,means,None
density=torch.zeros(10000,device='cuda',dtype=torch.float64)
for c in range(rank,10000,3):
 if sizes[c]:density[c]=stats(groups[c])[1].mean()
dist.all_reduce(density);density=density.cpu().numpy()
live=np.flatnonzero(sizes);scores=transfer[live]/density[live]
priority=np.lexsort((live,-scores));ids=live[priority];weights=np.exp((scores[priority]-max(scores))/.1)
tail=np.cumsum(weights[::-1])[::-1];remaining=K;budget=np.zeros(10000,dtype=int)
for i,c in enumerate(ids):
 budget[c]=min(sizes[c],round(remaining*weights[i]/tail[i]));remaining-=budget[c]
for c in ids:
 if remaining==0:break
 extra=min(sizes[c]-budget[c],remaining);budget[c]+=extra;remaining-=extra
assert remaining==0
out=R/'selected_ids';out.mkdir(exist_ok=True)
for c in range(rank,10000,3):
 if not budget[c]:continue
 p=root/f'mmd_{c}.npy'
 if p.exists():continue
 ids=groups[c]
 if len(ids)==budget[c]:sel=ids
 else:
  x,means,mat=stats(ids);sums=torch.zeros_like(means);used=torch.zeros(len(ids),device='cuda',dtype=torch.bool);picks=[]
  for m in range(1,budget[c]+1):
   # Diagonal K(i,i) = 1. Source MMD terms independent of the candidate cancel.
   i=int((sums-m*means).masked_fill(used,torch.inf).argmin());used[i]=True;picks.append(i)
   sums+=mat[i] if mat is not None else kernel(x[i:i+1],x)[0]
  sel=ids[picks]
 tmp=p.with_suffix('.part')
 with tmp.open('wb') as f:np.save(f,sel)
 tmp.replace(p)
dist.barrier()
if rank==0:
 from layout import key
 select=np.concatenate([np.load(root/f'mmd_{c}.npy') for c in np.flatnonzero(budget)]);assert len(np.unique(select))==K==len(select)
 shards=np.searchsorted(OFF[1:],select,side='right');row=np.array([ROWS[i][v-OFF[i]] for i,v in zip(shards,select)])
 np.savez(root/'cluster_statistics.npz',transfer=transfer,density=density,budget=budget,size=sizes)
 with gzip.open(out/'ids.jsonl.gz','wt') as f:
  for v,i,r in zip(select,shards,row):
   f.write(json.dumps(dict(record_key=key(i,r),shard=int(i),row=int(r),cluster=int(labels[v])))+'\n')
 tmp=out/'selected.part'
 with tmp.open('wb') as f:np.savez(f,global_index=select,shard=shards,row=row)
 tmp.replace(out/'selected.npz')
 print('selected',K,flush=True)
dist.destroy_process_group()
