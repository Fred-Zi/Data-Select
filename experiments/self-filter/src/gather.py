"""Public, deterministic scan frame. All coordinates are native zero-based parquet rows."""
import argparse
import heapq
import random
import re
import subprocess

from public_data import *


def key(pool, path, i):
    return sha(jbytes([*POOLS[pool], path, i]))


def rank(k):
    return sha(("42|sample|" + k).encode())


def choose(pool, name, first, count, cap):
    return set(heapq.nsmallest(cap, range(first, first+count),
                               key=lambda i: rank(key(pool, name, i))))


def convert(pool, entry, i, raw):
    name = entry["path"]
    record = key(pool, name, i)
    if pool == "janus":
        task = raw["category"]
        messages = raw["messages"]
        blobs = [x["bytes"] for x in (raw["images"] or [])]
    else:
        task = name.split(".")[0]
        messages = [{"role":"user","content":raw["user_content"]},
                    {"role":"assistant","content":raw["assistant_content"]}]
        blobs = [raw["image"]] if raw["image"] else []
    hashes = []
    for b in blobs:
        if not isinstance(b,bytes):
            raise ValueError("absent embedded image")
        h = sha(b)
        p = Path("data/images",h[:2],h)
        if not p.exists():
            atomic(p,b)
        hashes.append(h)
    return {"record_key":record,"pool":pool,"dataset_id":POOLS[pool][0],"revision":POOLS[pool][1],
            "shard_path":name,"row_index":i,"shard_lfs_sha256":entry["lfs"]["oid"],
            "task":task,"source_uuid":raw.get("uuid"),"messages":messages,"image_sha256":hashes,
            "image_count":len(hashes),"roles":[m["role"] for m in messages],
            "answer_sha256":sha((messages[-1]["content"] or "").encode())}


def visit(pool, entry):
    name=entry["path"]
    out=Path("data/scan") / pool / (Path(name).stem+".jsonl")
    if out.exists():return
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix(".partial")
    download=None
    if pool=="vinci":
        download=Path("data")/name
        if not download.exists():
            url=Source(pool,entry).url+"?download=true"
            partial=download.with_suffix(".parquet.part")
            subprocess.run(["curl","-fsSL","-C","-","--retry","5","--retry-all-errors","--speed-time","60",
                            "--speed-limit","1024","-o",str(partial),url],check=True)
            with partial.open("rb") as fd:
                digest=hashlib.file_digest(fd,"sha256").hexdigest()
            if digest!=entry["lfs"]["oid"]:raise ValueError((name,"LFS mismatch",digest))
            partial.replace(download)
        f=pq.ParquetFile(download, memory_map=True, pre_buffer=False)
        groups=list(range(f.num_row_groups))
        cap=2400
    else:
        f=pq.ParquetFile(Source(pool,entry), pre_buffer=False)
        # Several row groups per task so samples from distinct regions can enter.
        groups=list(range(f.num_row_groups))
        rng=random.Random(42+int(sha(name.encode())[:8],16))
        rng.shuffle(groups)
        groups=sorted(groups[:min(5,len(groups))])
        cap=3000
    total=0
    with temp.open("wb") as sink:
        for group in groups:
            first=sum(f.metadata.row_group(j).num_rows for j in range(group))
            n=f.metadata.row_group(group).num_rows
            ids=choose(pool,name,first,n,(cap+len(groups)-1)//len(groups))
            i=first
            for batch in f.iter_batches(batch_size=32,row_groups=[group],use_threads=False):
                for j in range(batch.num_rows):
                    if i+j not in ids:continue
                    raw=batch.slice(j,1).to_pylist()[0]
                    row=convert(pool,entry,i+j,raw)
                    sink.write(jbytes(row)+b"\n")
                    total+=1
                i+=batch.num_rows
    temp.replace(out)
    print("scan",pool,name,groups,total,flush=True)
    if download:download.unlink()  # verified public scratch shard; coordinates and selected image bytes persist


if __name__=="__main__":
    import sys
    pool=sys.argv[1]
    rows=entries(pool)
    if pool=="janus":
        rows=[e for e in rows if "-00000-of" in e["path"] or "python_chart-00001" in e["path"] or "demo-00003" in e["path"]]
    else:
        names=["plot2code_graphic","plot2code_circuit","plot2code_mmd","plot2code_molecule",
               "img2latex_1","img2svg_refine","web2html_refine","chart2code_1"]
        rows=sorted([e for e in rows if Path(e["path"]).stem in names],
                    key=lambda e:names.index(Path(e["path"]).stem))
    for e in rows:visit(pool,e)
