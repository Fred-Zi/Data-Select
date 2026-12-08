"""Exclusive ranges of frozen feature slots. A GPU may finish any unclaimed range."""
import fcntl,json,time
from pathlib import Path
from full_io import PROD,catalog,local_path,NDATA
from full_paths import allocation
from records import write,dumps

folder=PROD/"state/local-ranges"
def plan(db):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"plan.json").exists():return
    jobs=[]
    for sid,n in db.execute("select sid,count(*) from records where split='train' group by sid"):
        done={r[0] for r in db.execute("select slot from feats where sid=?",(sid,))}
        if len(done)==n:continue
        f=allocation(f"features-shard-{sid:02d}.bf16",n*2*NDATA)
        if not f.exists():
            if done:raise IOError("missing resumed vector file")
            with f.open('xb') as handle:handle.truncate(n*2*NDATA)
        assert f.stat().st_size==n*2*NDATA
        for start in range(0,n,1024):
            end=min(start+1024,n)
            if any(i not in done for i in range(start,end)):
                jobs.append([sid,start,end,n])
    write(folder/"plan.json",dumps(jobs))

def next_ranges():
    es=catalog();jobs=json.loads((folder/"plan.json").read_text())
    while True:
        unfinished=False
        for sid,start,end,n in jobs:
            name=f"{sid}-{start}";marker=folder/(name+".done")
            if marker.exists():continue
            unfinished=True
            from local_index import ready
            if not ready(es[sid]):continue
            with (folder/(name+".lock")).open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if marker.exists():continue
                yield es[sid],start,end,n
                write(marker,dumps([sid,start,end]))
        if not unfinished:return
        time.sleep(3)
