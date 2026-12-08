import argparse
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

from public_data import atomic, jbytes, sha
from contract import eligibility, processor
from gather import rank


def write_rows(path, rows):
    atomic(path, b"".join(jbytes(r)+b"\n" for r in rows))


def prep(path,p):
    path=Path(path)
    out=Path("data/eligible")/path.parent.name/path.name
    if out.exists():return
    bad=[]
    accepted=[]
    for line in path.open():
        row=json.loads(line)
        try:
            row.update(eligibility(row,p))
        except (ValueError, OSError, IndexError, OverflowError) as e:
            bad.append({"record_key":row["record_key"],"shard":row["shard_path"],"row":row["row_index"],"reason":str(e)})
            continue
        user=next(m["content"] for m in row["messages"] if m["role"]=="user")
        form=re.sub(r"\d+","#",user.lower().replace("<image>"," "))
        prefix=" ".join(re.findall(r"\w+|#",form)[:8])
        row["template_family"]=row["task"]+"|"+prefix
        row["group_answer"]=sha(" ".join(row["messages"][-1]["content"].split()).encode())
        if row["image_count"]==0:reason="no_image"
        elif row["image_count"]>1:reason="multi_image_unmapped_to_single_clip"
        else:reason=None
        row["support_reason"]=reason
        row["modality"]=("none" if not row["image_count"] else "one" if row["image_count"]==1 else "multiple")
        row["rounds"]=row["roles"].count("assistant")
        row["query_before_image"]=any("<image>" in m["content"] and bool(m["content"].split("<image>")[0].strip()) for m in row["messages"] if m["role"]=="user")
        accepted.append(row)
    write_rows(Path("manifests/exclusions")/path.parent.name/path.name,bad)
    write_rows(out,accepted)
    print("eligibility",path,len(accepted),len(bad),flush=True)


def stratified(rows,n,prior=()):
    groups=defaultdict(list)
    taken={r["record_key"] for r in prior}
    for row in sorted(rows,key=lambda r:(rank(r["record_key"]),r["record_key"])):
        if row["record_key"] not in taken:
            group=(row["task"],row["modality"],row["rounds"]>1,row["query_before_image"])
            groups[group].append(row)
    ordered=list(prior)
    from collections import deque
    queues={g:deque(groups[g]) for g in sorted(groups)}
    while len(ordered)<n and queues:
        for g in list(queues):
            ordered.append(queues[g].popleft())
            if not queues[g]:del queues[g]
            if len(ordered)==n:break
    return ordered


def freeze():
    paths=sorted(Path("data/eligible").glob("*/*.jsonl"))
    if Counter(p.parent.name for p in paths)!=Counter({"janus":9,"vinci":8}):raise ValueError(("incomplete scan",len(paths)))
    rows=[json.loads(line) for p in paths for line in p.open()]
    parents={}
    def root(x):
        parents.setdefault(x,x)
        while parents[x]!=x:
            parents[x]=parents[parents[x]]
            x=parents[x]
        return x
    def unite(a,b):
        x,y=sorted((root(a),root(b)))
        parents[y]=x
    for r in rows:
        family="tpl|"+r["template_family"]
        for item in ["ans|"+r["group_answer"]]+["img|"+x for x in r["image_sha256"]]:
            unite(family,item)
    sides=defaultdict(list)
    for r in rows:
        group=root("tpl|"+r["template_family"])
        r["duplicate_template_group"]=sha(group.encode())
        sides[r["duplicate_template_group"]].append(r)
    dev_groups={g for g in sides if int(sha(("42|dev|"+g).encode())[:8],16)%8==0}
    for pool in ("janus","vinci"):
        candidates=[r for r in rows if r["pool"]==pool]
        dev=stratified([r for r in candidates if r["duplicate_template_group"] in dev_groups],32)
        train=[r for r in candidates if r["duplicate_template_group"] not in dev_groups]
        if len(dev)!=32 or len(train)<10000:raise ValueError((pool,len(dev),len(train)))
        used=set(); dedup=[]
        for r in sorted(train,key=lambda x:x["record_key"]):
            k=(r["group_answer"],tuple(r["image_sha256"]))
            if k not in used: dedup.append(r);used.add(k)
        prior=[]
        write_rows(f"manifests/{pool}/dev.jsonl",dev)
        for n in (40,1000,10000):
            selected=stratified(dedup,n,prior)
            if len(selected)!=n:raise ValueError((pool,n,len(selected)))
            write_rows(f"manifests/{pool}/{n}.jsonl",selected)
            prior=selected
            print(pool,n,len(dev),dict(Counter(r["support_reason"] or "supported" for r in selected)),flush=True)
    write_rows("manifests/group_assignment.jsonl",({"id":r["record_key"],"source":r["pool"],"group":r["duplicate_template_group"],
               "template":r["template_family"],"partition":"holdout" if r["duplicate_template_group"] in dev_groups else "train"} for r in rows))
    locks={str(p):sha(p.read_bytes()) for p in sorted(Path("manifests").rglob("*.jsonl"))}
    atomic("manifests/lock.json", jbytes(locks))


if __name__=="__main__":
    import sys,time
    if sys.argv[1]=="prep":
        p=processor()
        pool=sys.argv[2]
        expected=9 if pool=="janus" else 8
        while True:
            paths=sorted(Path("data/scan",pool).glob("*.jsonl"))
            for path in paths:prep(path,p)
            if len(paths)==expected:break
            time.sleep(5)
    else:freeze()
