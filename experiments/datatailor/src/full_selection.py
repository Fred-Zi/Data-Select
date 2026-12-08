"""Compute all three DataTailor components for the complete eligible visual training pool."""
import collections, gzip, hashlib, json, math, os, re, sqlite3, time
from pathlib import Path
import torch,numpy as np
from full_io import PROD,NDATA,catalog
from full_census import connect
from full_paths import allocation
from full_ward import chain_ward,check,reference
from full_native import audit
from records import write,dumps
def quotas(weights,caps,total):
    """Capped proportional ideals then Hamilton rounding with stable task-name ties."""
    if not 0<=total<=sum(caps.values()):raise ValueError("unfillable visual budget")
    active=set(caps);ideals={k:0. for k in caps};left=total
    while active and left:
        denom=sum(weights[k] for k in sorted(active));ws={k:weights[k] if denom else 1. for k in active}
        denom=denom or len(active)
        generous=[k for k in sorted(active) if left*ws[k]/denom>=caps[k]]
        if not generous:
            for k in active:ideals[k]=left*ws[k]/denom
            break
        for k in generous:ideals[k]=float(caps[k]);left-=caps[k];active.remove(k)
    out={k:math.floor(v) for k,v in ideals.items()}
    for k in sorted(caps,key=lambda k:(-(ideals[k]%1),k)):
        if sum(out.values())==total:break
        if out[k]<caps[k]:out[k]+=1
    if sum(out.values())!=total:raise ValueError("Hamilton budget inconsistency")
    return ideals,out
def task_for(e):
    name=re.sub(r"_\d+$","",e["task"]) if e["pool"]=="vinci" else e["task"]
    return e["pool"]+"__"+name
def task_values(x,info,labels,progress=None):
    dev=x.device;n=len(x)
    cl,iv,cnt=np.unique(labels,return_inverse=True,return_counts=True)
    c=len(cl);idx=torch.as_tensor(iv,dtype=torch.long,device=dev)
    means=torch.zeros((c,NDATA),device=dev,dtype=torch.float64)
    means.index_add_(0,idx,x);means/=torch.as_tensor(cnt,device=dev)[:,None]
    norms=means.norm(dim=1,keepdim=True)
    if (norms==0).any():raise ValueError("undefined zero centroid")
    means/=norms
    peers=torch.ones(c,dtype=torch.float64,device=dev)
    if c>1:
        for i in range(0,c,512):
            prev=progress.execute("select vals from peers where first=?",(i,)).fetchone() if progress else None
            if prev:
                vals=np.frombuffer(prev[0],dtype="<f8").copy()
                peers[i:i+len(vals)]=torch.from_numpy(vals).to(dev)
                continue
            part=means[i:i+512];summ=torch.zeros(len(part),dtype=torch.float64,device=dev)
            for j in range(0,c,4096):
                sims=(part@means[j:j+4096].T).clamp_(-1,1).exp_()
                lo=max(i,j);hi=min(i+len(part),j+sims.shape[1])
                if hi>lo:
                    diag=torch.arange(lo,hi,device=dev);sims[diag-i,diag-j]=0
                summ+=sims.sum(1)
            peers[i:i+len(part)]=summ/(c-1)
            if progress:
                vals=peers[i:i+len(part)].cpu().numpy().astype("<f8",copy=False)
                with progress:progress.execute("insert into peers values(?,?)",(i,vals.tobytes()))
    rep=peers.cpu().numpy()[iv]*info
    uni=np.zeros(n,np.float64);zero=np.ones(n,dtype=bool)
    cuts=np.r_[0,np.cumsum(cnt)]
    sorted_rows=np.argsort(iv,kind="stable")
    uncommitted=0
    for k in np.flatnonzero(cnt>1):
        pos=sorted_rows[cuts[k]:cuts[k+1]]
        saved={i:(v,w) for i,v,w in progress.execute("select first,den,vals from distances where cluster=?",(int(k),))} if progress else {}
        missing=len(saved)!=(len(pos)+255)//256
        cu=x[torch.as_tensor(pos,device=dev)] if missing else None
        identical=missing and torch.equal(cu,cu[:1].expand_as(cu))
        ss=torch.as_tensor(info[pos],dtype=torch.float64,device=dev) if missing and not identical else None
        den=0.;zs=[]
        for i in range(0,len(pos),256):
            if i in saved:
                dsum,blob=saved[i];part_ws=np.frombuffer(blob,dtype="<f8")
            else:
                part=cu[i:i+256];dsum=0.;ws=torch.zeros(len(part),dtype=torch.float64,device=dev)
                if not identical:
                    for j in range(0,len(pos),4096):
                        d=torch.cdist(part,cu[j:j+4096])
                        lo=max(i,j);hi=min(i+len(part),j+d.shape[1])
                        if hi>lo:
                            diag=torch.arange(lo,hi,device=dev);d[diag-i,diag-j]=0
                        ws+=d@ss[j:j+4096];dsum+=float(d.sum())
                part_ws=ws.cpu().numpy().astype("<f8",copy=False)
                if progress:
                    progress.execute("insert into distances values(?,?,?,?)",(int(k),i,dsum,part_ws.tobytes()))
                    uncommitted+=len(part_ws)
                    if uncommitted>=512 or len(pos)>4096:
                        progress.commit();uncommitted=0
            den+=dsum;zs.append(part_ws)
        if den>0:uni[pos]=np.concatenate(zs)/(den/len(pos));zero[pos]=False
    if progress:progress.commit()
    return uni,rep,zero,c
def compute(db,task,sids):
    path=PROD/"scores"/(task+".npz")
    if path.exists():return path
    marks=",".join("?" for _ in sids)
    raw=db.execute(f"select r.gid,f.sid,f.slot,f.info,f.tau,r.turns,r.record_key from feats f join records r using(gid) where f.sid in ({marks}) and r.split='train' order by r.record_key",sids).fetchall()
    n=len(raw)
    gid=np.array([v[0] for v in raw],np.int64);src=np.array([v[1] for v in raw]);slot=np.array([v[2] for v in raw])
    info=np.array([v[3] for v in raw],np.float64);tau=np.array([v[4] for v in raw],np.float64);rounds=np.array([v[5] for v in raw],np.int32)
    if n==0:raise ValueError(("empty task",task))
    x=torch.empty((n,NDATA),dtype=torch.float64,device="cuda")
    for sid in np.unique(src):
        at=np.flatnonzero(src==sid);at=at[np.argsort(slot[at])]
        fp=allocation(f"features-shard-{sid:02d}.bf16",0)
        mm=np.memmap(fp,mode='r',dtype='<u2').reshape(-1,NDATA)
        for a in range(0,len(at),1024):
            pos=at[a:a+1024]
            xx=torch.from_numpy(np.array(mm[slot[pos]])).view(torch.bfloat16).to("cuda",dtype=torch.float64)
            x.index_copy_(0,torch.as_tensor(pos,device="cuda"),xx)
        del mm
    reference_check=check(x)
    if n<2:labels=np.zeros(n,np.int32)
    elif n<=3000:labels,_=reference(x.cpu().numpy())
    else:labels,_=chain_ward(x,PROD/"state/ward"/task)
    cache_dir=PROD/"state/relations";cache_dir.mkdir(exist_ok=True)
    with sqlite3.connect(cache_dir/(task+".sqlite")) as progress:
        progress.executescript("""
          create table if not exists signature(value text primary key);
          create table if not exists peers(first integer primary key,vals blob);
          create table if not exists distances(cluster integer,first integer,den real,vals blob,primary key(cluster,first));
        """)
        h=hashlib.sha256(gid.tobytes()+labels.tobytes()+info.tobytes()).hexdigest()
        progress.execute("insert or ignore into signature values(?)",(h,))
        if progress.execute("select count(*) from signature").fetchone()[0]!=1:raise ValueError("relation checkpoint/input mismatch")
        progress.commit()
        uni,rep,zero,clusters=task_values(x,info,labels,progress)
    progress.close();del x
    def rank(v):return np.argsort(np.argsort(v,kind="stable"),kind="stable")/n
    ranks=[rank(c) for c in (info,uni,rep)]
    score=(ranks[0]*rounds+ranks[1]+ranks[2])/(rounds+2)
    # Native small-pool scripts leave 0/0 for zero-distance clusters and divide by 0 for no peers.
    # Save a separately labelled reconstruction of the native ranking where it is defined.
    u0=uni.copy();u0[zero]=np.nan
    native_order=np.argsort(gid,kind="stable")
    def orank(a):
        out=np.empty(n,dtype=np.float64)
        out[native_order]=np.argsort(np.argsort(a[native_order].astype(np.float32)))/n
        return out
    orig=(orank(info)*rounds+orank(u0)+orank(rep))/(rounds+2) if clusters>1 else np.full(n,np.nan)
    with open(str(path)+".tmp","wb") as fh:
        np.savez(fh,gid=gid,info=info,tau=tau,rounds=rounds,cluster=labels,uni=uni,rep=rep,zero_distance=zero,rank_info=ranks[0],rank_uni=ranks[1],rank_rep=ranks[2],score=score,original_score=orig)
    os.replace(str(path)+".tmp",path)
    write(PROD/"logs"/(task+"-numeric.json"),dumps(dict(n=n,clusters=clusters,neutral_zero_count=int(zero.sum()),single_cluster=clusters==1,ward_reference=reference_check,peak_cuda=torch.cuda.max_memory_allocated())))
    print("scored task",task,n,clusters,flush=True);return path
def run():
    if not (PROD/"state/features.done").exists():raise RuntimeError("full train-side feature extraction incomplete")
    db=connect();es=catalog();tasks=collections.defaultdict(list);weights={};caps={};sources={}
    for sid,n in db.execute("select sid,count(*) from feats group by sid"):
        t=task_for(es[sid]);tasks[t].append(sid);sources[t]=es[sid]["pool"]
    for t,sids in sorted(tasks.items()):
        p=compute(db,t,sids)
        with np.load(p) as f:
            caps[t]=len(f['gid']);weights[t]=caps[t]*float(f['tau'].mean())**2
    pop=json.loads((PROD/"manifests/population.json").read_text());k=pop["K"]
    cfg=json.loads((PROD/"configs/run.json").read_text());scope=cfg["quota"]
    if scope=="by-source":
        counts={p:sum(n for t,n in caps.items() if sources[t]==p) for p in ('janus','vinci')}
        _,target=quotas(counts,counts,k);ideals={};budgets={}
        for p,amount in target.items():
            c={t:n for t,n in caps.items() if sources[t]==p}
            i,b=quotas({t:weights[t] for t in c},c,amount);ideals.update(i);budgets.update(b)
    elif scope=="pooled":
        ideals,budgets=quotas(weights,caps,k)
    else:raise ValueError(scope)
    assert sum(caps.values())==pop["N"] and sum(budgets.values())==k
    db.execute("create table if not exists picked(gid integer primary key, task text not null, score real not null,taskrank integer not null)")
    with db:
        db.execute("delete from picked")
        for t,amount in sorted(budgets.items()):
            with np.load(PROD/"scores"/(t+".npz")) as f:
                order=np.argsort(-f['score'],kind='stable')[:amount];g=f['gid'];s=f['score']
                db.executemany("insert into picked values(?,?,?,?)",((int(g[i]),t,float(s[i]),r) for r,i in enumerate(order,1)))
    if db.execute("select count(*) from picked join records using(gid) where nimg<1 or split!='train' or status!='eligible'").fetchone()[0]:raise ValueError("invalid selection")
    path=PROD/"selected_ids/visual-10pct.jsonl.gz";n=0;counts=collections.Counter();hash_ids=hashlib.sha256()
    with gzip.open(str(path)+'.tmp','wt') as f:
        for gid,key,sid,idx,nimg,t,score,rk in db.execute("select gid,record_key,sid,source_row,nimg,task,score,taskrank from picked join records using(gid) order by task,taskrank"):
            e=es[sid];counts[e['pool']]+=1;n+=1;hash_ids.update(key)
            f.write(dumps(dict(gid=gid,record_key=key.hex(),source=e['pool'],shard=e['path'],row=idx,image_count=nimg,task=t,score=score,within_task_rank=rk))+"\n")
    assert n==k;os.replace(str(path)+'.tmp',path)
    meta=dict(N=pop['N'],K=n,scope=scope,sources=dict(counts),task_capacity=caps,task_weight=weights,task_ideal=ideals,task_quota=budgets,ordered_raw_id_sha256=hash_ids.hexdigest(),algorithm='fixed, exact Ward and exact all pairs, BF16 Qwen features')
    audit(db,weights,caps,k)
    write(PROD/"manifests/selection-summary.json",json.dumps(meta,indent=2));write(PROD/"state/selection.done",dumps(meta))
if __name__=="__main__":run()

