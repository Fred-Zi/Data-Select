import os, json, math
import numpy as np
import torch
from catalog import *
D=4096
DEVICE=os.environ.get('SCAL_CUR_DEVICE','cuda')
def files(c,pool):
    for si,path in c.execute('select si,feature_path from shards where pool=? order by si',(pool,)):
        n=c.execute('select count(*) from records where si=? and fi is not null',(si,)).fetchone()[0]
        assert os.path.getsize(path)==n*D*4
        if n:yield si,np.memmap(path,dtype='<f4',mode='r',shape=(n,D))
def blocks(c,pool):
    for si,arr in files(c,pool):
        for off in range(0,len(arr),512):
            yield si,off,torch.tensor(arr[off:off+512].copy(),dtype=torch.float64,device=DEVICE)
def norm(x,mean,std):
    x=(x-mean)/std
    return x/torch.linalg.vector_norm(x,dim=1,keepdim=True).clamp_min(1e-300)
def basis(g):
    lam,vec=np.linalg.eigh(g.cpu().numpy());lam=np.maximum(lam[::-1],0);vec=vec[:,::-1];assert lam.sum()>0
    k=int(np.searchsorted(np.cumsum(lam),.9*lam.sum())+1);assert lam[k-1]>0
    return torch.tensor((vec[:,:k]/np.sqrt(lam[:k])).copy(),device=DEVICE),k
def test(c,pool):
    samples=[];count=0
    for _,_,block in blocks(c,pool):
        samples.append(block[:40-count]);count+=len(samples[-1])
        if count==40:break
    x=torch.cat(samples)
    if len(x)<3:raise RuntimeError('not enough native features for audit')
    x=norm(x,x.mean(0),torch.where(x.std(0,unbiased=False)>0,x.std(0,unbiased=False),1))
    # For a small matrix, compare equivalent Gram evaluation on the active feature subspace.
    # Use all 4096 feature dimensions, as in the production path.
    v,k=basis(x.T@x);val=((x@v)**2).sum(1).cpu().numpy()
    u,s,_=np.linalg.svd(x.cpu().numpy(),full_matrices=False);k2=np.searchsorted(np.cumsum(s*s),.9*(s*s).sum())+1
    ref=(u[:,:k2]**2).sum(1);idx=np.arange(len(ref));K=max(1,round(len(ref)/10))
    agree=np.array_equal(np.lexsort((idx,-val))[:K],np.lexsort((idx,-ref))[:K])
    assert k==k2 and np.allclose(val,ref,rtol=1e-7,atol=1e-8) and agree
    return dict(rank=k,max_abs=float(np.abs(val-ref).max()),topK_identical=bool(agree))
def run():
    c=dbopen();shards=plan()
    assert len(shards)==c.execute('select count(*) from shards where done=1').fetchone()[0]
    assert not c.execute('select 1 from records r join shards s on r.si=s.si where s.pool="janus" and r.images="[]" and r.tag not like "excluded:%" limit 1').fetchone()
    pools=['janus','vinci'];N={p:c.execute("select count(*) from records r join shards s on r.si=s.si where pool=? and tag not like 'excluded:%'",(p,)).fetchone()[0] for p in pools}
    K={p:N[p]//10 for p in pools};left=(sum(N.values())+5)//10-sum(K.values())
    for p in sorted(pools,key=lambda p:(-int(N[p]%10),p))[:left]:K[p]+=1
    result={}
    for p in pools:
        audit=test(c,p);tot=torch.zeros(D,dtype=torch.float64,device=DEVICE);ss=tot.clone();n=0
        for _,_,x in blocks(c,p):tot+=x.sum(0);ss+=(x*x).sum(0);n+=len(x)
        mu=tot/n;std=(ss/n-mu.square()).clamp_min(0).sqrt();std[std==0]=1
        G=torch.zeros((D,D),device=DEVICE,dtype=torch.float64)
        for _,_,x in blocks(c,p):
            y=norm(x,mu,std);G.addmm_(y.T,y)
        v,k=basis(G);c.execute('create index if not exists feature_lookup on records(si,fi) where fi is not null')
        for si,off,x in blocks(c,p):
            scores=(norm(x,mu,std)@v).square().sum(1).cpu().tolist();assert all(math.isfinite(t) for t in scores)
            c.executemany('update records set score=? where si=? and fi=?',[(z,si,off+j) for j,z in enumerate(scores)])
        c.commit()
        c.execute('update records set sel=0 where si in (select si from shards where pool=?)',(p,))
        c.execute('update records set sel=1 where k in (select k from records r join shards s on s.si=r.si where s.pool=? and r.score is not null order by r.score desc,k limit ?)',(p,K[p]))
        missing=max(0,K[p]-n)
        if missing:
            c.create_function('fallback',1,lambda key:digest('42|fallback|'+key),deterministic=True)
            c.execute("update records set sel=1 where k in (select k from records r join shards s on s.si=r.si where s.pool=? and tag not like 'excluded:%' and score is null order by fallback(k),k limit ?)",(p,missing))
        c.commit()
        dest=P('selected_ids')/(p+'.jsonl');tmp=dest.with_suffix('.tmp');total=0
        with tmp.open('w') as f:
            for key,si,i,tag,z in c.execute('select k,r.si,i,tag,score from records r join shards s on s.si=r.si where pool=? and sel=1 order by score desc,k',(p,)):
                f.write(compact(dict(record_key=key,source=p,shard=shards[si]['path'],row_index=i,support=tag,score=z,fallback=z is None))+'\n');total+=1
        assert total==K[p];tmp.replace(dest)
        result[p]=dict(N=N[p],K=K[p],scorable=n,rank=k,fallback=missing,selected_sha256=checksum(dest),validation=audit)
    atomic('progress/selection.json',result)
if __name__=='__main__':run()
