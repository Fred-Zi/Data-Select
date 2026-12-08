"""Full-pool spherical Lloyd assignment, all 10,000 centroids, 50 iterations."""
import os
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from layout import R,N,K,D,build,mmap
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',timeout=timedelta(hours=6))
root=R/'clusters';root.mkdir(exist_ok=True)
if rank==0:build()
dist.barrier();cpu=mmap();sl=np.linspace(0,N,4,dtype=int);start,end=sl[rank:rank+2]
points=torch.from_numpy(cpu[start:end]).cuda();clusters=10000
torch.set_float32_matmul_precision('high')
state=root/'lloyd.pt'
if state.exists():
 saved=torch.load(state,map_location='cpu',weights_only=True);centers=saved['centers'].cuda();first=saved['iteration']
else:
 pick=np.random.RandomState(1234).choice(N,clusters,replace=False);centers=F.normalize(torch.from_numpy(cpu[pick]).cuda().float());first=0
for epoch in range(first,51):
 total=torch.zeros_like(centers);counts=torch.zeros(clusters,dtype=torch.long,device='cuda');labels=[]
 for idx in range(0,len(points),2048):
  x=points[idx:idx+2048].float();scores=x@centers.T;y=scores.argmax(dim=1)
  if epoch==50:labels.append(y.cpu().numpy().astype('int32'));continue
  total.index_add_(0,y,x);counts+=torch.bincount(y,minlength=clusters)
 if epoch==50:
  np.save(root/f'labels_{rank}.npy',np.concatenate(labels));break
 dist.all_reduce(total);dist.all_reduce(counts)
 empty=counts==0
 if empty.any():
  replace=np.random.RandomState(1234+epoch).choice(N,int(empty.sum()),replace=False)
  total[empty]=torch.from_numpy(cpu[replace]).cuda().float()
 centers=F.normalize(total)
 if rank==0:
  tmp=state.with_suffix('.tmp');torch.save(dict(centers=centers.cpu(),iteration=epoch+1),tmp);tmp.replace(state)
  print('iteration',epoch+1,'empty',int(empty.sum()),flush=True)
 dist.barrier()
dist.barrier()
if rank==0:
 np.save(root/'centroids.npy',centers.cpu().numpy());labels=np.concatenate([np.load(root/f'labels_{i}.npy') for i in range(3)]);assert labels.shape==(N,)
 np.save(root/'labels.npy',labels)
dist.destroy_process_group()
