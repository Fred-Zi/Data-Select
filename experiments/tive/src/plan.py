import argparse, hashlib, json, sqlite3
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[1]
M=R/'manifests'; B=128
def save(path, obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(path)
def hashfile(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_order(name,ids):
    path=M/(name+'.npy');tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.save(f,np.asarray(ids,dtype=np.int64))
    tmp.replace(path)
def quota(counts,weights,k):
    counts=np.asarray(counts,dtype=int);weights=np.asarray(weights,dtype=float)
    assert 0<=k<=counts.sum() and np.isfinite(weights).all() and (weights>=0).all()
    alloc=np.zeros_like(counts)
    while k:
        ix=np.flatnonzero(alloc<counts);w=weights[ix]
        if not w.sum():w=np.ones(len(ix))
        targets=k*w/w.sum();limits=counts[ix]-alloc[ix]
        full=targets>=limits
        if full.any():
            alloc[ix[full]]+=limits[full];k-=int(limits[full].sum());continue
        floor=np.floor(targets).astype(int);alloc[ix]+=floor;k-=int(floor.sum())
        take=np.argsort(-(targets-floor),kind='stable')[:k];alloc[ix[take]]+=1;break
    return alloc
def groups(catalog=None, vinci=False):
    path = catalog or (M / 'catalog.sqlite')
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    where = "dev=0 AND file GLOB 'vinci_*'" if vinci else "dev=0"
    tasks = [r[0] for r in db.execute(f'select distinct task from samples where {where} order by task')]
    groups = [np.fromiter((r[0] for r in db.execute(
        f'select id from samples where {where} and task=? order by id', (t,))), dtype=np.int64)
        for t in tasks]
    return db, tasks, groups

def plan():
    db,ts,gr=groups();allids=np.sort(np.concatenate(gr));counts=np.array([len(x) for x in gr])
    assert len(allids)==1977834
    rng=np.random.default_rng(42);warm=quota(counts,np.ones(len(gr)),len(allids)*8//100)
    ids=np.concatenate([rng.choice(g,int(k),replace=False) for g,k in zip(gr,warm)])
    rng.shuffle(ids)
    write_order('warm',ids);write_order('features',allids)
    dev=[r[0] for r in db.execute('select id from samples where dev=1 order by id')];assert len(dev)==64
    write_order('dev',dev)
    save(M/'plan.json',dict(N=len(allids),K=len(allids)//10,warm=len(ids),tasks=ts,counts=counts.tolist(),warm_by_task=warm.tolist(),block=B,
        catalog_sha256=hashfile(M/'catalog.sqlite'),orders={s:hashfile(M/(s+'.npy')) for s in ('warm','features','dev')}))
def select(catalog=None, vinci=False):
    d,ts,gr=groups(catalog, vinci);plan=json.loads((M/'plan.json').read_text());order=np.load(M/'features.npy')
    # Index by stable catalog ID while preserving original feature-file order.
    task=np.full(order.max()+1,-1,dtype=np.int32)
    for n,g in enumerate(gr):task[g]=n
    sums=np.zeros((len(ts),8192),dtype=np.float64);norms=np.zeros(len(ts));counts=np.zeros(len(ts),dtype=int)
    def batches():
        for i in range(0,len(order),B):
            with np.load(R/'results/features'/f'{i//B:06d}.npz',allow_pickle=False) as f:
                ids=f['ids'];assert np.array_equal(ids,order[i:i+B])
                x=f['gradient'].astype(np.float64);raw=f['norm'].astype(np.float64)
                assert np.isfinite(x).all() and np.isfinite(raw).all()
                lens=np.linalg.norm(x,axis=1);x/=np.maximum(lens[:,None],1e-12)
                yield ids,task[ids],x,raw
    for ids,t,x,norm in batches():
        for j in np.unique(t):
            mask=t==j;sums[j]+=x[mask].sum(axis=0);norms[j]+=norm[mask].sum();counts[j]+=int(mask.sum())
    assert np.array_equal(counts,[len(g) for g in gr]);means=sums/counts[:,None];difficulty=norms/counts
    alloc=quota(counts,difficulty,plan['K']);values=np.zeros(len(task),dtype=float)
    raw_norm=np.zeros(len(task),dtype=np.float32)
    checked=False
    for ids,t,x,raw in batches():
        values[ids]=np.einsum('ij,ij->i',x,means[t]);raw_norm[ids]=raw
        if not checked and len(x)>=8:
            sample=x[:8];np.testing.assert_allclose((sample@sample.T).mean(1),sample@sample.mean(0),atol=2e-12);checked=True
    np.savez(R/'results/instance_scores.npz',ids=order,influence=values[order],gradient_norm=raw_norm[order])
    rng=np.random.default_rng(42);chosen=[]
    for g,k in zip(gr,alloc):
        z=.001*values[g];p=np.exp(z-z.max());p/=p.sum()
        chosen.extend(rng.choice(g,size=int(k),replace=False,p=p).tolist())
    assert len(chosen)==len(set(chosen))==plan['K']
    rng.shuffle(chosen);write_order('final',chosen)
    import gzip
    with gzip.open(M/'selected_ids.tsv.gz','wt') as f:
        f.write('index\trecord_key\ttask\n')
        for i in chosen:
            key,t=d.execute('select hex(key),task from samples where id=? and dev=0',(i,)).fetchone()
            f.write(f'{i}\t{key.lower()}\t{t}\n')
    d.close()
    save(M/'selection.json',dict(N=len(order),K=len(chosen),tasks=ts,task_mean_gradient_norm=difficulty.tolist(),allocation=alloc.tolist(),
            selection_sha256=hashfile(M/'final.npy'),scores_sha256=hashfile(R/'results/instance_scores.npz')))
if __name__=='__main__':
    import sys
    (select if sys.argv[1]=='select' else plan)()
