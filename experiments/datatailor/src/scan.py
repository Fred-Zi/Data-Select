"""Deterministic bounded source scan. Up to 3200 rows per public shard."""
import argparse, io, re, time
from pathlib import Path
from collections import Counter
from PIL import Image
import pyarrow.parquet as pq
from acquire import SETS,VINCI
from records import digest,dumps,write
import os

def normalize(s):
    return re.sub(r"\s+"," ",s).strip().lower()
def template(messages):
    # The instruction up to its first line/sentence or 120 chars identifies repeating prompts.
    user=next(x["content"] for x in messages if x["role"]=="user").replace("<image>","").strip()
    lead=re.split(r"[\n.!?。！？]|\x60\x60\x60",user,1)[0][:120]
    lead=re.sub(r"https?://\S+|\d+","@",normalize(lead))
    system=" ".join(normalize(x["content"]) for x in messages if x["role"]=="system")
    return digest(dumps([system,lead]))
def scan(pool,path):
    repo,rev,_,_=SETS[pool]; base=Path("downloads",pool)
    shard=str(path.relative_to(base))
    keypath=Path("artifacts/scan",pool,path.stem+".jsonl")
    if keypath.exists():return
    keypath.parent.mkdir(parents=True,exist_ok=True)
    blobdir=Path("artifacts/images");blobdir.mkdir(exist_ok=True)
    p=pq.ParquetFile(path); reasons=Counter();types=Counter()
    task=path.stem.split("-000")[0] if pool=="janus" else path.stem
    scans=0; group_offset=0
    # Multiple row groups are represented. A one-group shard uses its first 3200 rows.
    with open(str(keypath)+".tmp","w") as f,open(str(keypath)+".rejects","w") as bad:
        for g in range(p.num_row_groups):
            limit=min(p.metadata.row_group(g).num_rows,3200//p.num_row_groups+int(g<3200%p.num_row_groups))
            off=0
            for b in p.iter_batches(batch_size=24,row_groups=[g]):
                for row in b.to_pylist()[:limit-off]:
                    i=group_offset+off;off+=1;scans+=1
                    key=digest(dumps([repo,rev,shard,i]))
                    try:
                        if pool=="janus":
                            msgs=row["messages"]; pics=row["images"] or []
                        else:
                            msgs=[dict(role="user",content=row["user_content"]),dict(role="assistant",content=row["assistant_content"])]
                            pics=row.get("images",row.get("image"))
                            pics=[] if pics is None else pics if isinstance(pics,list) else [pics]
                        if not msgs or msgs[-1]["role"]!="assistant" or not msgs[-1]["content"].strip(): raise ValueError("missing-final-answer")
                        if not all(isinstance(m["content"],str) and m["role"] in ("user","assistant","system") for m in msgs): raise ValueError("unsupported-native-message")
                        if sum(m["content"].count("<image>") for m in msgs)!=len(pics): raise ValueError("unmatched-image-placeholder")
                        hashes=[]
                        for v in pics:
                            buf=v.get("bytes") if isinstance(v,dict) else v
                            if not isinstance(buf,bytes):raise ValueError("missing-image-bytes")
                            h=digest(buf);fp=blobdir/h
                            if not fp.exists():
                                with Image.open(io.BytesIO(buf)) as im: im.verify()
                                tmp=fp.with_suffix(f".{os.getpid()}.tmp");tmp.write_bytes(buf);os.replace(tmp,fp)
                            hashes.append(h)
                        gt=msgs[-1]["content"]; blocks=re.findall(r"\x60\x60\x60[^\n]*\n(.*?)\x60\x60\x60",gt,re.S)
                        code="\n".join(blocks) if blocks else gt
                        usr=next(m["content"] for m in msgs if m["role"]=="user")
                        order="no-image" if not pics else "image-first" if usr.lstrip().startswith("<image>") else "text-first"
                        rounds=sum(m["role"]=="assistant" for m in msgs)
                        family=template(msgs)
                        item=dict(record_key=key,dataset_id=repo,revision=rev,shard_path=shard,row_index=i,source=pool,task=task,template_family=family,upstream_id=row.get("uuid"),messages=msgs,roles=[m["role"] for m in msgs],image_sha256=hashes,image_count=len(hashes),code_sha256=digest(code),answer_sha256=digest(gt),normalized_code=digest(normalize(code)),stratum=[task,min(2,len(hashes)),min(2,rounds),order],rounds=rounds)
                        f.write(dumps(item)+"\n");types[str(item["stratum"])]+=1
                    except (ValueError,KeyError,TypeError,StopIteration,OSError) as ex:
                        reason=str(ex)[:150];reasons[reason]+=1;bad.write(dumps([key,i,reason])+"\n")
                if off>=limit:break
            group_offset+=p.metadata.row_group(g).num_rows
    os.replace(str(keypath)+".tmp",keypath)
    write(str(keypath)+".stats",dumps(dict(shard=shard,schema=str(p.schema_arrow),total=p.metadata.num_rows,n_scanned=scans,valid=types,rejects=reasons)))
    print("scanned",pool,path.name,scans,dict(types),dict(reasons),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("pool",choices=["janus","vinci"]);pool=ap.parse_args().pool
    while True:
        data=Path("downloads",pool)
        for path in sorted(data.rglob("*.parquet")):
            if Path(str(path)+".lock.json").exists():scan(pool,path)
        if len(list(Path("artifacts/scan",pool).glob("*.jsonl")))>=(7 if pool=="janus" else len(VINCI)):break
        time.sleep(5)

