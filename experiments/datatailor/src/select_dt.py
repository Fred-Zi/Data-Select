import argparse, json, math, re, subprocess, sys, time, resource
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import pdist
from records import lines,write,dumps,as_jsonl,digest
from features import feature_path

def allocate(weights,total,caps):
    result={k:0 for k in weights};ideal={k:0.0 for k in weights}
    todo=total
    while todo:
        available=[k for k in weights if caps[k]>result[k]]
        if not available:raise ValueError("quota exceeds capacity")
        den=sum(weights[k] for k in available)
        q={k:todo*(weights[k]/den if den else 1/len(available)) for k in available}
        for k in available:
            ideal[k]=result[k]+q[k]
            v=min(caps[k]-result[k],math.floor(q[k]));result[k]+=v;todo-=v
        for k in sorted(available,key=lambda k:(-(q[k]%1),k)):
            if not todo:break
            if result[k]<caps[k]:result[k]+=1;todo-=1
    return result,ideal

def original(pool,rows,arrays,size):
    base=Path("artifacts/original",pool,str(size));base.mkdir(parents=True,exist_ok=True)
    vec,info,tau=arrays
    tasks=[r["task"] for r in rows];starts=[0]+[i for i in range(1,len(tasks)) if tasks[i]!=tasks[i-1]]
    ends=[s-1 for s in starts[1:]]+[len(tasks)-1]
    for name,x in zip(["total_global_llava665k_hidden_state.pt","informativeness.pt","tau.pt"],(vec,info,tau)):
        torch.save(torch.tensor(x),base/name)
    write(base/"llava_v1_5_mix665k.json",dumps([dict(record_key=r["record_key"],conversations=[m for m in r["messages"] if m["role"]!="system"]) for r in rows]))
    output={}
    ranklog=base/"original-ranks.jsonl"
    write(ranklog,"")
    for script in ["make_clustering.py","relationship_value_calculation.py","datatailor_selector.py"]:
        src=Path("upstream/verified-tree",script).read_text()
        for name,values in [('st',starts),('ed',ends),('mix_st',starts),('mix_ed',ends)]:
            src=re.sub(r"(?m)^(    "+name+r" = )\[[0-9][0-9, ]*\]",lambda m:m[1]+repr(values),src)
        src=src.replace("num = 665298","num = "+str(len(rows))).replace("range(0, 12)","range(0, "+str(len(starts))+")").replace("ratio = 0.15","ratio = 0.10")
        marker="        for i in range(0, total):"
        if script=="datatailor_selector.py":
            assert marker in src
            capture='        with open("original-ranks.jsonl","a") as fp:\n            for ordinal, (value, index) in enumerate(pair_DATATAILOR, 1):\n                fp.write(json.dumps(dict(record_key=json_info[index]["record_key"], score=float(value), within_task_rank=ordinal, floor_budget=total))+"\\n")\n'
            src=src.replace(marker,capture+marker)
        write(base/script,src)
        with (base/(script+".log")).open("w") as log:
            ret=subprocess.run([sys.executable,script],cwd=base,stdout=log,stderr=subprocess.STDOUT)
        output[script]=ret.returncode
        if ret.returncode:break
    chosen=base/"llava_v1_5_mix665k_0.15_final.json"
    ids=[x["record_key"] for x in json.loads(chosen.read_text())] if chosen.exists() and all(v==0 for v in output.values()) else []
    write(base/"status.json",dumps(dict(exit_codes=output,selected=ids,n_supported=len(rows))))
    as_jsonl(f"selected_ids/{pool}-{size}-original.jsonl",({"record_key":k} for k in ids))
    ranking={r["record_key"]:r for r in lines(ranklog)}
    orig_arrays={s:torch.load(base/(s+".pt"),weights_only=True).numpy() for s in ("uniqueness","representativeness") if (base/(s+".pt")).exists() and output.get("relationship_value_calculation.py")==0}
    observed=[]
    for i,r in enumerate(rows):
        k=r["record_key"];item=dict(record_key=k,task=r["task"],info=float(info[i]),tau=float(tau[i]),**{a:b for a,b in ranking.get(k,{}).items() if a!="record_key"})
        item["nonfinite"]=[]
        for name,ar in orig_arrays.items():
            val=float(ar[i]);item[name]=val if math.isfinite(val) else None
            if not math.isfinite(val):item["nonfinite"].append(name)
        observed.append(item)
    as_jsonl(f"scores/{pool}-{size}-original.jsonl",observed)
    return base

def run(pool,size):
    started=time.monotonic();all_rows=list(lines(f"manifests/{pool}/{size}.jsonl"))
    yes=sorted((r for r in all_rows if r["image_count"]),key=lambda r:(r["task"],r["record_key"]))
    no=[r for r in all_rows if not r["image_count"]]
    k=(len(all_rows)+5)//10
    caps={"native":len(yes),"fallback":len(no)};main,_=allocate(caps,k,caps)
    sizes=defaultdict(int)
    for r in yes:sizes[r["task"]]+=1
    write(f"logs/memory-plan-{pool}-{size}.json",dumps(dict(task_sizes=sizes,ward_min_condensed_f64_bytes={t:n*(n-1)*4 for t,n in sizes.items()},pairwise_block_rows=128)))
    by=defaultdict(list);vectors=[];infos=[];taus=[]
    for j,r in enumerate(yes):
        with np.load(feature_path(pool,r["record_key"])) as f:
            vectors.append(f["feature"]);infos.append(float(f["info"]));taus.append(float(f["tau"]))
        by[r["task"]].append(j)
    vec=np.array(vectors,dtype=np.float32);info=np.array(infos,dtype=np.float32);tau=np.array(taus,dtype=np.float32)
    ref=original(pool,yes,(vec,info,tau),size) if yes else None
    weights={t:len(idx)*float(tau[idx].mean())**2 for t,idx in by.items()}
    allocation,ideal=allocate(weights,main["native"],sizes)
    scores=[];chosen=[];cluster_offset=0;refvalues={}
    if ref:
        for col in ("uniqueness","representativeness"):
            if (ref/(col+".pt")).exists():
                refvalues[col]=torch.load(ref/(col+".pt"),weights_only=True).numpy()
    for t,idx in by.items():
        x=vec[idx]; iv=info[idx]; n=len(idx)
        if n>1:
            z=linkage(pdist(x.astype(np.float64)),method="ward")
            cluster=fcluster(z,0.1*z[-1,2],criterion="distance")
        else:cluster=np.ones(1,dtype=int)
        labels,inv=np.unique(cluster,return_inverse=True);count=len(labels)
        means=np.stack([x[inv==c].mean(axis=0) for c in range(count)])
        norm=np.linalg.norm(means,axis=1,keepdims=True)
        if np.any(norm==0): raise ValueError("undefined centroid cosine in "+t)
        unit=means/norm
        peer=np.ones(count,np.float64)
        if count>1:
            for a in range(0,count,128):
                sims=np.exp(np.clip(unit[a:a+128]@unit.T,-1,1).astype(np.float64))
                sims[np.arange(len(sims)),np.arange(a,a+len(sims))]=0
                peer[a:a+len(sims)]=sims.sum(1)/(count-1)
        uni=np.zeros(n,np.float64);rep=np.zeros(n,np.float64);deg=[[] for _ in idx]
        for c in range(count):
            pos=np.flatnonzero(inv==c);u=torch.from_numpy(x[pos]);s=torch.from_numpy(iv[pos])
            den=0.; weighted=[]
            if not torch.equal(u,u[:1].expand_as(u)):
                for a in range(0,len(pos),128):
                    d=torch.cdist(u[a:a+128],u)
                    weighted.append((d@s).numpy());den+=float(d.double().sum())
            if den>0:uni[pos]=np.concatenate(weighted)/(den/len(pos))
            else:
                for i in pos:deg[i].append("zero-within-cluster-distance")
            # The public code multiplies by the original information score (line 82).
            rep[pos]=peer[c]*iv[pos]
            if count==1:
                for i in pos:deg[i].append("single-cluster-neutral-peer")
        def ranks(a):return np.argsort(np.argsort(a,kind="stable"),kind="stable")/n
        ranki,ranku,rankr=map(ranks,(iv,uni,rep))
        taskrows=[]
        for local,j in enumerate(idx):
            row=yes[j];rr=row["rounds"]; score=float((ranki[local]*rr+ranku[local]+rankr[local])/(rr+2))
            key=row["record_key"]
            item=dict(record_key=key,task=t,supported=True,score=score,direction="descending",info=float(iv[local]),tau=float(tau[j]),cluster=int(inv[local]+cluster_offset),uniqueness=float(uni[local]),representativeness=float(rep[local]),normalized=[ranki[local],ranku[local],rankr[local]],degenerate=deg[local])
            for name,value in refvalues.items():
                rv=float(value[j]);item["original_"+name]=rv if math.isfinite(rv) else None
                repaired = ("zero-within-cluster-distance" if name=="uniqueness" else "single-cluster-neutral-peer") in deg[local]
                if math.isfinite(rv) and not repaired:
                    if not np.isclose(rv,item[name],rtol=1e-4,atol=1e-5):raise ValueError((name,key,rv,item[name]))
            taskrows.append(item)
        cluster_offset+=count
        taskrows.sort(key=lambda r:(-r["score"],r["record_key"]))
        for order,item in enumerate(taskrows,1):item["within_task_rank"]=order
        scores.extend(taskrows);chosen.extend(dict(record_key=r["record_key"],task=t,selection="native",score=r["score"]) for r in taskrows[:allocation[t]])
    no.sort(key=lambda r:(digest("42|fallback|"+r["record_key"]),r["record_key"]))
    for i,r in enumerate(no):
        scores.append(dict(record_key=r["record_key"],task=r["task"],score=None,supported=False,reason="no-image",fallback_rank=i+1))
        if i<main["fallback"]:chosen.append(dict(record_key=r["record_key"],task=r["task"],selection="fallback",score=None,reason="no-image"))
    assert len({r["record_key"] for r in chosen})==len(chosen)==k
    as_jsonl(f"scores/{pool}-{size}-fixed.jsonl",scores);as_jsonl(f"selected_ids/{pool}-{size}-fixed.jsonl",chosen)
    write(f"logs/selection-{pool}-{size}.json",dumps(dict(n=len(all_rows),k=k,main=main,weights=weights,ideal=ideal,capacities=sizes,apportioned=allocation,elapsed=time.monotonic()-started,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
    print("selected",pool,size,len(chosen),main,flush=True)
if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("pool");arg.add_argument("size",type=int);a=arg.parse_args();run(a.pool,a.size)

