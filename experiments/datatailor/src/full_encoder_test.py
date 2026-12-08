"""Exercise fresh long and short image features without using any saved per-sample features."""
import json
import os
import sqlite3
from pathlib import Path
from full_census import connect,schema
from full_io import PROD,catalog,local_path
from records import dumps,write

def run():
    if PROD==Path("production") or os.environ.get("DT_EVICT_PUBLIC_CACHE")!="0" or os.environ.get("DT_REUSE_DIAGNOSTIC")!="0":
        raise RuntimeError("fresh encoder validation requires its isolated output and disabled cache")
    for name in ("state","logs","configs","manifests","scores"):
        (PROD/name).mkdir(parents=True,exist_ok=True)
    db=connect();schema(db)
    public=sqlite3.connect("file:production/state/corpus.sqlite?mode=ro",uri=True,timeout=60)
    columns=[r[1] for r in db.execute("pragma table_info(records)")]
    cols=",".join(columns)
    for p in ("janus","vinci"):
        ready=[e["id"] for e in catalog() if e["pool"]==p and local_path(e).exists()]
        marks=",".join("?" for _ in ready)
        q=f"select {cols} from records where sid in ({marks}) and status='eligible' and nimg>=1"
        for order in ("length desc, gid","length asc, gid"):
            row=public.execute(q+" order by "+order+" limit 1",ready).fetchone()
            db.execute(f"insert or ignore into records({cols}) values("+",".join(["?"]*len(row))+")",row)
    public.close()
    db.execute("update main.records set split='train'");db.commit();db.close()
    write(PROD/"state/split.done",dumps(dict(diagnostic_only=True)))
    from full_features import run as extract
    extract()
    db=connect();es=catalog()
    vals=[dict(source=es[s]["pool"],gid=g,record_key=k.hex(),length=ln,nimg=im,entropy=inf,tau=t,seconds=sec,reused=bool(rr))
          for s,g,k,ln,im,inf,t,sec,rr in db.execute("select r.sid,gid,record_key,length,nimg,info,tau,seconds,reused from records r join feats using(gid) order by r.sid,gid")]
    assert len(vals)==4 and not any(v["reused"] for v in vals)
    write("production/logs/fresh-visual-features.json",dumps(dict(samples=vals,resources=json.load(open(PROD/"state/features.done")))))
if __name__=="__main__":run()
