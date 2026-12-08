"""Warm the next training samples in RAM while the GPU works on its current batch."""
import json
import os
import sqlite3
import time
from contextlib import ExitStack, closing
from pathlib import Path
import numpy as np

root=Path("production")
state=root/"state"

def main():
    plan=np.load(root/"training/mixed-order.npy",mmap_mode="r")
    with closing(sqlite3.connect(f"file:{state}/corpus.sqlite?mode=ro",uri=True)) as db, ExitStack() as stack:
        handles={}
        next_pos=0
        while next_pos<len(plan) and not (state/"needs-attention").exists():
            cache_path=root/"logs/local-pack-cache.json"
            if cache_path.is_file():
                cache=json.loads(cache_path.read_text())
                if cache["bytes"]==cache["total_bytes"]:return
            progress=state/"train-progress.json"
            last=json.loads(progress.read_text())["positions"][1] if progress.is_file() else 0
            next_pos=max(next_pos,last)
            stop=min(len(plan),last+64)
            while next_pos<stop:
                gid=int(plan[next_pos])
                name,offset,count=db.execute("select pack,offset,nbytes from assets where gid=?",(gid,)).fetchone()
                if name not in handles:
                    loc=json.loads((state/(name+".location.json")).read_text())
                    directory=root/"objects" if loc["mount"]=="data" else Path("datatailor-visual-overflow-production")
                    handles[name]=stack.enter_context((directory/name).open("rb",buffering=0))
                fd=handles[name].fileno()
                for pos in range(offset,offset+count,1<<20):
                    size=min(1<<20,offset+count-pos)
                    if len(os.pread(fd,size,pos))!=size:raise IOError(f"short read for {gid}")
                next_pos+=1
            time.sleep(2)

if __name__=="__main__":main()
