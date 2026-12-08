"""Ward nearest-neighbor chain with exact all-active-point searches, FP64 centroids."""
import os,math,json,time
from pathlib import Path
import numpy as np,torch
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import pdist
from records import write,dumps

def flat_partition(n,edges,heights):
    if n==1:return np.zeros(1,np.int32)
    parent=np.arange(n,dtype=np.int32)
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    cut=0.1*float(heights.max())
    for (a,b),h in zip(edges,heights):
        if h<=cut:
            a,b=root(int(a)),root(int(b))
            if a!=b:parent[max(a,b)]=min(a,b)
    return np.unique([root(i) for i in range(n)],return_inverse=True)[1].astype(np.int32)
def canonical(labels):
    first={}
    return np.asarray([first.setdefault(int(x),i) for i,x in enumerate(labels)])
def chain_ward(x,folder=None):
    n=len(x)
    if n==1:return np.zeros(1,np.int32),np.empty(0)
    cent=x.clone();dev=x.device
    norm=torch.einsum('ij,ij->i',cent,cent)
    size=torch.ones(n,dtype=torch.float64,device=dev)
    alive=np.ones(n,dtype=bool);loc=np.arange(n,dtype=np.int32);ids=np.arange(n,dtype=np.int32)
    chain=[];first=0;k=0
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        sf=folder/'cursor.json';resume=sf.exists()
        mode='r+' if resume else 'w+'
        edges=np.memmap(folder/'pairs.i32',dtype='<i4',mode=mode,shape=(n-1,2))
        heights=np.memmap(folder/'heights.f64',dtype='<f8',mode=mode,shape=(n-1,))
    else:
        edges=np.empty((n-1,2),np.int32);heights=np.empty(n-1);resume=False
    def merge(a,b):
        i,j=int(loc[a]),int(loc[b])
        wa=size[i];wb=size[j];combined=wa+wb
        cent[j].add_((cent[i]-cent[j])*(wa/combined))
        norm[j]=cent[j].dot(cent[j])
        size[j]=combined;size[i]=0
        alive[a]=False
    def compact():
        nonlocal cent,size,norm,ids,loc
        ids=np.flatnonzero(alive).astype(np.int32);positions=torch.as_tensor(loc[ids].astype(np.int64),device=dev)
        cent=cent.index_select(0,positions);size=size.index_select(0,positions);norm=norm.index_select(0,positions)
        loc[ids]=np.arange(len(ids),dtype=np.int32)
    if resume:
        saved=json.loads(sf.read_text());assert saved['n']==n
        for i in range(saved['k']):
            a,b=edges[i];merge(int(a),int(b))
            if n-i-1<=len(ids)//2:compact()
        k=saved['k'];chain=saved['chain']
    while k<n-1:
        if not chain:
            while not alive[first]:first+=1
            chain=[first]
        a=chain[-1];ix=int(loc[a])
        dot=torch.mv(cent,cent[ix])
        ds=(norm+norm[ix]-2*dot).clamp_min_(0)
        ds.mul_(size*size[ix]/(size+size[ix]))
        ds.masked_fill_(size==0,math.inf);ds[ix]=math.inf
        best=ds.argmin()
        if len(chain)>=2:
            prev=int(loc[chain[-2]])
            best=torch.where(ds[prev]<=ds[best],prev,best)
        bx=int(best);b=int(ids[bx])
        if len(chain)<2 or chain[-2]!=b:
            chain.append(b);continue
        chain=chain[:-2]
        height=math.sqrt(2*float(ds[bx]));a,b=sorted((a,b))
        edges[k]=[a,b];heights[k]=height;merge(a,b);k+=1
        if n-k<=len(ids)//2:compact()
        if folder and (k%1024==0 or k==n-1):
            edges.flush();heights.flush();write(sf,dumps(dict(n=n,k=k,chain=chain)))
            if k%8192==0:print("ward merges",folder.name,k,n-1,flush=True)
    return flat_partition(n,edges,heights),np.asarray(heights)
def reference(x):
    z=linkage(pdist(x),method="ward")
    return fcluster(z,.1*z[-1,2],criterion="distance"),z[:,2]
def check(x,seed=42):
    ix=np.sort(np.random.default_rng(seed).choice(len(x),min(len(x),256),replace=False))
    q=x[torch.as_tensor(ix,device=x.device)]
    if len(q)<2:return dict(n=len(q))
    pred,h=chain_ward(q);ref,rh=reference(q.cpu().numpy())
    delta=float(np.max(np.abs(np.sort(h)-np.sort(rh))))
    match=bool(np.array_equal(canonical(pred),canonical(ref)))
    if not match or not np.allclose(np.sort(h),np.sort(rh),rtol=1e-7,atol=1e-5):
        raise ValueError(("Ward reference mismatch",len(ix),delta,match))
    return dict(n=len(ix),max_abs_height_error=delta,identical_cut_partition=match)

