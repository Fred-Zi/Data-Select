"""Group before splitting. Freeze all nested pool IDs without looking at method scores."""
import collections, hashlib, json, time
from pathlib import Path
import torch
from records import load_proc, lines, digest, encode, dumps, write, as_jsonl

def build():
    rows={}
    for path in sorted(Path("artifacts/scan").glob("*/*.jsonl")):
        for r in lines(path): rows[r["record_key"]]=r
    assert len(list(Path("artifacts/scan/janus").glob("*.jsonl")))==7
    assert len(list(Path("artifacts/scan/vinci").glob("*.jsonl")))==7
    parent={}
    def root(a):
        while a in parent and parent[a]!=a:
            parent[a]=parent.get(parent[a],parent[a]);a=parent[a]
        return a
    known={}
    for k,r in rows.items():
        ids=["t:"+r["template_family"],"c:"+r["normalized_code"]]+["i:"+h for h in r["image_sha256"]]
        for x in ids:
            if x in known:
                a,b=sorted((root(k),root(known[x])))
                if a!=b:parent[b]=a
            else: known[x]=k
    groups=collections.defaultdict(list)
    for k in rows: groups[root(k)].append(k)
    for group,keys in groups.items():
        for k in keys:rows[k]["group_key"]=group
    # Hold out entire connected components. Prefer one sufficiently populated component per
    # source/modality; break ties by seeded digest. Never remove the last training stratum.
    train_counts=collections.Counter((r["source"],dumps(r["stratum"])) for r in rows.values())
    hold=set()
    for pool in ("janus","vinci"):
        strata=sorted({dumps(r["stratum"]) for r in rows.values() if r["source"]==pool})
        for stratum in strata:
            want=(48+len(strata)-1)//len(strata)
            choices=[]
            for g,keys in groups.items():
                usable=sum(1 for k in keys if rows[k]["source"]==pool and dumps(rows[k]["stratum"])==stratum)
                if usable: choices.append((0 if usable>=want else 1,abs(len(keys)-want),digest("42|dev|"+g),g,usable))
            def nheld():return sum(1 for g in hold for k in groups[g] if rows[k]["source"]==pool and dumps(rows[k]["stratum"])==stratum)
            for _,_,_,g,usable in sorted(choices):
                if nheld()>=want:break
                if g in hold: continue
                delta=collections.Counter((rows[k]["source"],dumps(rows[k]["stratum"])) for k in groups[g])
                if any(train_counts[t]-n < min(1,train_counts[t]) for t,n in delta.items()):continue
                train_counts.subtract(delta);hold.add(g)
    as_jsonl("manifests/groups.jsonl",({"record_key":k,"group_key":root(k),"partition":"dev-side" if root(k) in hold else "train-side"} for k in sorted(rows)))
    proc=load_proc()
    def balanced(keys):
        buckets=collections.defaultdict(list)
        for k in keys:buckets[dumps(rows[k]["stratum"])].append(k)
        for b in buckets.values():b.sort(key=lambda k:(digest("42|sample|"+k),k),reverse=True)
        while any(buckets.values()):
            for t in sorted(buckets):
                if buckets[t]:yield buckets[t].pop()
    work={}
    for pool in ("janus","vinci"):
        keys=[k for k in rows if rows[k]["source"]==pool]
        for side in ("train","dev"):
            work[pool,side]=balanced(k for k in keys if (root(k) in hold)==(side=="dev"))
            # Materialize immediately: generator inputs must bind this pool and side now.
            work[pool,side]=iter(list(work[pool,side]))
    chosen=collections.defaultdict(list)
    torch.set_num_threads(2)
    auditcache=Path("artifacts/eligibility.jsonl")
    cache={r["record_key"]:r for r in lines(auditcache)} if auditcache.exists() else {}
    with auditcache.open("a",buffering=1) as af:
        for size in (40,1000,10000):
            for pool in ("janus","vinci"):
                for side,goal in [("dev",32),("train",size)]:
                    out=chosen[pool,side]
                    while len(out)<goal:
                        k=next(work[pool,side],None)
                        if k is None:break
                        row=rows[k]
                        if k not in cache:
                            try:
                                _,_,audit=encode(proc,row)
                                ok=audit["length"]<=32768
                                c=dict(record_key=k,eligible=ok,reason=None if ok else "over-32768",**audit)
                            except (ValueError,OSError,RuntimeError) as ex:
                                c=dict(record_key=k,eligible=False,reason=str(ex))
                            af.write(dumps(c)+"\n");cache[k]=c
                        if cache[k]["eligible"]:out.append(dict(row,audit=cache[k]))
                    path=Path("manifests",pool,f"{'dev' if side=='dev' else str(size)}.jsonl")
                    as_jsonl(path,out)
                    write(path.with_suffix(".sha256"),digest(path.read_bytes())+"\n")
                    print("frozen",pool,side,size,len(out),flush=True)
                if not chosen[pool,"dev"] or not chosen[pool,"train"]:raise RuntimeError("empty group-isolated partition")
            write(f"manifests/ready-{size}","ok\n")
    as_jsonl("manifests/eligibility-exclusions.jsonl",(x for x in cache.values() if not x["eligible"]))
if __name__=="__main__":build()

