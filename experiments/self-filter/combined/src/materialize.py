"""Restore the selected native records by public source coordinates; frozen selector stays unchanged."""
from collections import Counter
import gzip
import io
import shutil
import sqlite3
import random
import zlib

from common import *
import pyarrow.parquet as pq


def place_image(h,b):
    primary=WORK/"data/images"/h[:2]/h
    if primary.exists():return
    # Both volumes are part of the assigned machine. Choose by free space, with no fixed reserve.
    aux=Path(os.getenv("SF_SECOND_IMAGE_VOLUME","/root/self-filter-visual-images"))
    aux.mkdir(parents=True,exist_ok=True)
    primary.parent.mkdir(parents=True,exist_ok=True)
    target=(aux/h[:2]/h) if shutil.disk_usage(aux).free>shutil.disk_usage(WORK).free and os.stat(aux).st_dev!=os.stat(WORK).st_dev else primary
    if primary.is_symlink() and not primary.exists():
        raise RuntimeError(("missing previously archived image",primary))
    if not target.exists():atomic(target,b)
    if target!=primary and not primary.exists():primary.symlink_to(target)


def ids_in_step_order(k):
    ids=list(range(1,k+1));random.Random(42).shuffle(ids)
    return ids


def main():
    mark=WORK/"manifests/train_ready.json"
    if mark.exists():return
    sel=json.loads((WORK/"selected_ids/done.json").read_bytes())
    cfg=json.loads((WORK/"configs/final_budget.json").read_bytes()); mode=cfg["mode"]
    if mode not in ("one_epoch","smoke_10"):raise ValueError("final SFT budget")
    plan=ids_in_step_order(sel["K"])
    wanted=set(plan if mode=="one_epoch" else plan[:160])
    db=sqlite3.connect(f"file:{WORK/'selected_ids/coordinates.sqlite'}?mode=ro",uri=True)
    store=sqlite3.connect(WORK/"manifests/selected_native.sqlite")
    store.executescript("""create table if not exists samples(sel integer primary key,key text unique,pool text,raw_zlib blob);
                           create table if not exists completed(tag text primary key);""")
    for e in listing():
        tag=e["tag"]
        if store.execute("select 1 from completed where tag=?",(tag,)).fetchone():continue
        missing={n:(s,h) for n,s,h in db.execute("select row_num,sel,key from selected where tag=?",(tag,)) if s in wanted}
        if not missing:
            store.execute("insert into completed values(?)",(tag,));store.commit();continue
        # Restore labels/grid/length computed on the identical pinned image and conversation.
        metas={}
        for meta in sorted((WORK/"features"/tag).glob("*.done")):
            d=json.loads(meta.read_bytes());base=d["first"]
            if not any(i in missing for i in range(base,base+d["rows"])):continue
            for ln in gzip.decompress(meta.with_suffix(".jsonl.gz").read_bytes()).splitlines():
                m=json.loads(ln)
                if m["row_index"] in missing:metas[m["row_index"]]=m
        existing={s for (s,) in store.execute("select sel from samples where pool=?",(e["pool"],))}
        missing={i:pair for i,pair in missing.items() if pair[0] not in existing}
        if missing:
            with shard(e) as path:
                pf=pq.ParquetFile(path,memory_map=True,pre_buffer=False)
                offset=0
                for arr in pf.iter_batches(batch_size=64,use_threads=False):
                    for j in range(arr.num_rows):
                        i=offset+j
                        if i not in missing:continue
                        s,h=missing.pop(i)
                        row,blobs=simple_record(e,i,arr.slice(j,1).to_pylist()[0]);m=metas[i]
                        if h!=row["record_key"] or row["image_sha256"]!=m["image_sha256"] or len(blobs)!=1 or m["state"]!="visual_eligible":
                            raise ValueError(("coordinate integrity",tag,i))
                        row.update(m)
                        row["dataset_id"],row["revision"]=POOLS[row["pool"]]
                        place_image(row["image_sha256"][0],blobs[0])
                        store.execute("insert into samples values(?,?,?,?)",(s,h,e["pool"],zlib.compress(jbytes(row),level=3)))
                    offset+=arr.num_rows
                    if offset%4096==0:store.commit()
                    if not missing:break
            if missing:raise ValueError(("missing source rows",tag,len(missing)))
        store.execute("insert into completed values(?)",(tag,));store.commit()
        print("materialized",tag,store.execute("select count(*) from samples").fetchone()[0],flush=True)
    n=store.execute("select count(*) from samples").fetchone()[0]
    if n!=len(wanted):raise ValueError(("wrong SFT materialization size",n,len(wanted)))
    db.close();store.close()
    ordered=plan if mode=="one_epoch" else plan[:160]
    atomic(WORK/"manifests/train_order.json",jbytes(ordered))
    atomic(mark,jbytes({"mode":mode,"full_selected":sel["K"],"distinct_sft_ids":n,"padded_repeats":0,
                        "last_batch":len(ordered)%16 or 16,"updates":(len(ordered)+15)//16,"ordered_id_sha256":sha(jbytes(ordered))}))


if __name__=="__main__":main()
