import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/"combined"
sys.path.insert(0,str(ROOT/"src"))
os.chdir(ROOT)
from public_data import BASE,POOLS,atomic,jbytes,sha


def listing():
    all_entries=[]
    for pool in POOLS:
        entries=json.loads((ROOT/"public"/(pool+".tree.json")).read_bytes())
        for e in entries:
            if e["path"].endswith(".parquet"):
                all_entries.append(dict(e,pool=pool,tag=pool+"_"+Path(e["path"]).stem))
    return sorted(all_entries,key=lambda e:(e["size"],e["tag"]))


def raw_key(e,i):
    return sha(jbytes([*POOLS[e["pool"]],e["path"],i]))


def scratch():
    p=Path(os.getenv("SF_SHARD_SCRATCH","/dev/shm/self-filter-combined"))
    p.mkdir(exist_ok=True,parents=True)
    return p


@contextlib.contextmanager
def shard(e):
    repo,rev=POOLS[e["pool"]]
    target=scratch()/(e["tag"]+".parquet")
    if not target.exists():
        part=target.with_suffix(".part")
        url=f"{BASE}/datasets/{repo}/resolve/{rev}/{e['path']}?download=true"
        subprocess.run(["curl","-fsSL","--retry","6","--retry-all-errors","--connect-timeout","12",
                        "--speed-limit","1024","--speed-time","60","-C","-","-o",str(part),url],check=True)
        with part.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=e["lfs"]["oid"] or part.stat().st_size!=e["size"]:
            part.unlink(missing_ok=True)
            raise ValueError((e["path"],"public shard checksum",actual))
        part.replace(target)
    try:yield target
    finally:
        # All persistent products live outside this ephemeral, task-owned directory.
        target.unlink(missing_ok=True)


def simple_record(e,i,raw):
    key=raw_key(e,i)
    if e["pool"]=="janus":
        messages=raw["messages"]; embeds=raw["images"] or []; blobs=[x.get("bytes") for x in embeds];task=raw["category"]
    else:
        messages=[{"role":"user","content":raw["user_content"]},{"role":"assistant","content":raw["assistant_content"]}]
        blobs=[raw["image"]] if raw["image"] else [];task=Path(e["path"]).stem
    return {"record_key":key,"pool":e["pool"],"task":task,"shard_path":e["path"],"row_index":i,
            "messages":messages,"image_count":len(blobs),"image_sha256":[sha(b) if b else None for b in blobs]},blobs
