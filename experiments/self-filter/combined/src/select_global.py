"""Exact global greedy Self-Filter, one device-resident feature index, no pairwise square matrix."""
import gzip
import sqlite3
import time

from common import *
import numpy as np
import torch


def nearest(x,index,available,k):
    sims=torch.mv(x,x[index]).masked_fill_(~available,-torch.inf)
    threshold=torch.topk(sims,k,sorted=True).values[-1]
    above=torch.where(sims>threshold)[0]
    equal=torch.where(sims==threshold)[0][:k-len(above)]
    chosen=torch.cat((above,equal))
    chosen=chosen[torch.argsort(chosen,stable=True)]
    chosen=chosen[torch.argsort(sims[chosen],descending=True,stable=True)]
    return chosen,sims[chosen]


def verify(x,w):
    # Numerical witness on real features. Dense scalar exhaustive reference used only on this slice.
    x=x[:96].contiguous()
    s=w[:len(x)].clone()
    sim=(x.double().cpu()@x.double().cpu().T).numpy(); scores=s.cpu().numpy().copy()
    active=torch.ones(len(x),device=x.device,dtype=torch.bool); live=np.ones(len(x),bool)
    ids=[];ref=[]
    for _ in range(min(9,len(x)-10)):
        i=int(s.masked_fill(~active,-torch.inf).argmax());active[i]=False;ids.append(i)
        j=int(np.where(live,scores,-np.inf).argmax());live[j]=False;ref.append(j)
        near,vals=nearest(x,i,active,10);s[near]-=s[i]*vals.double().square()
        pool=np.flatnonzero(live);neighbors=pool[np.argsort(-sim[j,pool],kind="stable")[:10]]
        scores[neighbors]-=scores[j]*sim[j,neighbors]**2
    if ids!=ref:raise ValueError(("reference selection",ids,ref))
    return {"sample":len(x),"greedy_ids":ids,"float64_reference":ref}


def checkpoint(path,**arrays):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:np.savez(f,**arrays)
    tmp.replace(path)


@torch.inference_mode()
def main():
    t=time.monotonic()
    mark=WORK/"selected_ids/done.json"
    if mark.exists():return
    freeze=json.loads((WORK/"manifests/frozen.json").read_bytes())
    n,k=freeze["N"],freeze["K"]
    db=sqlite3.connect(f"file:{WORK/'manifests/catalog.sqlite'}?mode=ro",uri=True)
    # Rank by stable public ID in all ties. SQLite keys are fixed-length SHA256 BLOBs.
    bykey=np.fromiter((x[0] for x in db.execute("select i from train order by key")),np.int64,count=n)
    all_rows=freeze["eligible_before_holdout"]
    pos=np.full(all_rows,-1,np.int64);pos[bykey]=np.arange(n)
    score_net=WORK/"adapters/mixed/256/joint/scorer.pt"
    w=torch.load(score_net,map_location="cuda",weights_only=True)["weight"].reshape(-1).float()
    # Match the published float32 cosine formula. Disable TF32 for ranking arithmetic.
    torch.set_float32_matmul_precision("highest")
    X=torch.empty((n,1536),device="cuda",dtype=torch.float32)
    initial=torch.empty(n,device="cuda",dtype=torch.float32)
    cursor=0
    for e in listing():
        for path in sorted((WORK/"features"/e["tag"]).glob("*.done")):
            st=json.loads(path.read_bytes()); count=st["features"]
            if not count:continue
            inds=pos[cursor:cursor+count]; keep=inds>=0
            raw=path.with_suffix(".npy")
            if sha(raw.read_bytes())!=st["sha256_features"]:raise ValueError(("feature digest",raw))
            if keep.any():
                a=torch.from_numpy(np.load(raw,allow_pickle=False)[keep]).to("cuda")
                dest=torch.from_numpy(inds[keep]).to("cuda")
                initial[dest]=-torch.mv(a,w)
                X[dest]=torch.nn.functional.normalize(a,dim=1)
            cursor+=count
    if cursor!=all_rows or not initial.isfinite().all():raise ValueError("catalog coverage")
    atomic(WORK/"logs/global_topk_reference.json",jbytes(verify(X,initial.double())))
    log=WORK/"selected_ids"
    state=log/"resume.npz"
    identity=sha(jbytes([freeze["catalog_base_sha256"],sha(score_net.read_bytes()),n,k]))
    current=initial.double()
    avail=torch.ones(n,device="cuda",dtype=torch.bool)
    keys=np.zeros(k,np.int64); values=np.zeros(k,np.float64)
    neigh=np.zeros((k,10),np.int32);cos=np.zeros((k,10),np.float32)
    begin=0
    if state.exists():
        with np.load(state,allow_pickle=False) as z:
            if str(z["identity"])!=identity:raise ValueError("selector checkpoint identity")
            begin=int(z["step"]);current=torch.from_numpy(z["current"]).to("cuda")
            keys[:begin]=z["keys"];values[:begin]=z["values"];neigh[:begin]=z["neighbors"];cos[:begin]=z["cos"]
            avail[torch.from_numpy(keys[:begin]).to("cuda")]=False
    for step in range(begin,k):
        index=int(current.masked_fill(~avail,-torch.inf).argmax()); avail[index]=False
        score=current[index].clone()
        indexes,sim=nearest(X,index,avail,10)
        current[indexes]-=score*sim.double().square()
        keys[step]=index;values[step]=float(score);neigh[step]=indexes.cpu().numpy();cos[step]=sim.cpu().numpy()
        if (step+1)%1024==0 or step+1==k:
            end=step+1
            checkpoint(state,identity=identity,step=end,current=current.cpu().numpy(),keys=keys[:end],values=values[:end],
                       neighbors=neigh[:end],cos=cos[:end])
            atomic(log/"progress.json",jbytes({"selected":end,"target":k,"identity":identity}))
            print("global selected",end,k,round(time.monotonic()-t,1),flush=True)
    # Map global vector rows back to immutable public coordinates and stable ID.
    step_by_pos=np.zeros(n,np.int32);step_by_pos[keys]=np.arange(1,k+1)
    difficulty=initial.cpu().numpy();ranks=np.empty(n,np.int32)
    ranks[np.argsort(-difficulty,kind="stable")]=np.arange(1,n+1)
    scorepath=WORK/"scores/global.jsonl.gz";qpath=WORK/"selected_ids/coordinates.sqlite";tmp=qpath.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    sql=sqlite3.connect(tmp);sql.execute("create table selected(sel integer primary key, id integer, key text unique, pool text, tag text, row_num integer, difficulty real, effective real)")
    per={}
    with gzip.open(scorepath.with_suffix(".tmp"),"wt",encoding="utf8",compresslevel=1) as file:
        for i,key,pool,tag,row in db.execute("select i,key,pool,tag,row_num from train order by i"):
            v=pos[i];s=int(step_by_pos[v]);h=key.hex()
            file.write(json.dumps({"record_key":h,"pool":pool,"initial_score":float(difficulty[v]),"initial_rank":int(ranks[v]),"selection_step":s or None},separators=(",",":"))+"\n")
            if s:
                sql.execute("insert into selected values(?,?,?,?,?,?,?,?)",(s,i,h,pool,tag,row,float(difficulty[v]),float(values[s-1])))
                per[pool]=per.get(pool,0)+1
    sql.execute("create index source_position on selected(tag,row_num)");sql.commit()
    with gzip.open(WORK/"selected_ids/ordered.jsonl.gz","wt",encoding="utf8",compresslevel=1) as f:
        for s,key,pool,tag,row in sql.execute("select sel,key,pool,tag,row_num from selected order by sel"):
            f.write(json.dumps({"selection_step":s,"record_key":key,"pool":pool,"source_shard":tag,"row_index":row})+"\n")
    sql.close();db.close();tmp.replace(qpath);scorepath.with_suffix(".tmp").replace(scorepath)
    np.savez(log/"trace.npz",catalog_ids_sorted_by_key=bykey,selected_pos=keys,effective_score=values,neighbors=neigh,cosine=cos)
    if len(set(keys.tolist()))!=k or sum(per.values())!=k:raise ValueError("selected budget mismatch")
    atomic(mark,jbytes({"N":n,"K":k,"selected_by_source":per,"no_image_selected":0,"fallback":0,"identity":identity,
                        "runtime_process_s":time.monotonic()-t,"peak_cuda_allocated":torch.cuda.max_memory_allocated(),
                        "peak_cuda_reserved":torch.cuda.max_memory_reserved()}))
    print(mark.read_text(),flush=True)


if __name__=="__main__":main()
