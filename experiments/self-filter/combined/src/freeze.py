"""Build an exact full catalog, union duplicate/template components, and freeze visual-only train/dev."""
from collections import Counter,defaultdict,deque
import gzip
import heapq
import sqlite3
import time

from common import *
import numpy as np

def stratum_sample(items,n,salt):
    bins=defaultdict(list)
    for r in items:bins[r["task"]].append(r)
    groups={g:deque(sorted(a,key=lambda r:sha((salt+r["record_key"]).encode()))) for g,a in sorted(bins.items())}
    out=[]
    while len(out)<n and groups:
        for g in list(groups):
            out.append(groups[g].popleft())
            if not groups[g]:del groups[g]
            if len(out)==n:break
    return out


def link(path,target):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.symlink_to(Path(target).resolve())

def media_path(row):
    folder="dev_media" if row.get("restore_native") else "anchors"
    return WORK/folder/row["record_key"][:2]/row["record_key"]


def select_dev(db,pool,anchors,comp,root,templates):
    salt="42|mixed-dev|"
    limit=128
    cached=[a for a in anchors if a["pool"]==pool and comp[root(a["family"])]<=limit]
    if len(cached)>=32:
        return stratum_sample(cached,32,salt),limit
    sizes=Counter()
    for family,n in db.execute("select family,count(*) from records where pool=? group by family",(pool,)):
        sizes[comp[root(family)]]+=n
    num=0
    for group_size,count in sorted(sizes.items()):
        num+=count
        if num>=32:
            limit=max(limit,group_size)
            break
    if num<32:raise ValueError(("fewer than 32 visual development candidates",pool,num))
    cached=[a for a in anchors if a["pool"]==pool and comp[root(a["family"])]<=limit]
    chosen=stratum_sample(cached,32,salt)
    missing=32-len(chosen)
    if not missing:return chosen,limit
    cached_keys={a["record_key"] for a in chosen}
    best=defaultdict(list)
    for i,key,tag,family,block,pos in db.execute("select i,key,tag,family,block,pos from records where pool=?",(pool,)):
        if comp[root(family)]>limit:continue
        key=key.hex()
        if key in cached_keys:continue
        task=templates[family].partition("|")[0]
        row={"i":i,"record_key":key,"pool":pool,"task":task,"family":family,"tag":tag,"block":block,"pos":pos,"restore_native":True}
        item=(-int(sha((salt+key).encode()),16),i,row)
        heap=best[task]
        if len(heap)<missing:heapq.heappush(heap,item)
        elif item[:2]>heap[0][:2]:heapq.heapreplace(heap,item)
    chosen+=stratum_sample([item[2] for heap in best.values() for item in heap],missing,salt)
    if len(chosen)!=32:raise ValueError(("development row coverage",pool,len(chosen)))
    return chosen,limit


def restore_dev_media(rows):
    import pyarrow.parquet as pq
    by_tag=defaultdict(list)
    for row in rows:
        if row.get("restore_native"):
            p=media_path(row)
            if not (p.with_suffix(".json.gz").exists() and p.with_suffix(".image").exists()):
                by_tag[row["tag"]].append(row)
    for e in listing():
        if e["tag"] not in by_tag:continue
        wanted={}
        for row in by_tag[e["tag"]]:
            meta=WORK/"features"/e["tag"]/f"{row['block']:08}.jsonl.gz"
            for ln in gzip.decompress(meta.read_bytes()).splitlines():
                m=json.loads(ln)
                if m["record_key"]==row["record_key"]:
                    wanted[m["row_index"]]=(row,m);break
            else:raise ValueError(("missing public source coordinate",row["record_key"]))
        with shard(e) as path:
            pf=pq.ParquetFile(path,memory_map=True,pre_buffer=False)
            offset=0
            for g in range(pf.num_row_groups):
                end=offset+pf.metadata.row_group(g).num_rows
                if any(offset<=idx<end for idx in wanted):
                    base=offset
                    for batch in pf.iter_batches(batch_size=64,row_groups=[g],use_threads=False):
                        for idx in [x for x in wanted if base<=x<base+batch.num_rows]:
                            row,m=wanted.pop(idx)
                            native,blobs=simple_record(e,idx,batch.slice(idx-base,1).to_pylist()[0])
                            if native["record_key"]!=row["record_key"] or native["image_sha256"]!=m["image_sha256"] or len(blobs)!=1:
                                raise ValueError(("development coordinate changed",idx))
                            p=media_path(row)
                            atomic(p.with_suffix(".image"),blobs[0])
                            atomic(p.with_suffix(".json.gz"),gzip.compress(jbytes({**native,**m}),compresslevel=3,mtime=0))
                        base+=batch.num_rows
                        if not wanted:break
                offset=end
                if not wanted:break
        if wanted:raise ValueError(("missing development images",e["tag"],len(wanted)))


def main():
    if not (WORK/"manifests/extracted.done").exists():raise RuntimeError("full extraction pending")
    mark=WORK/"manifests/frozen.json"
    if mark.exists():return
    t=time.monotonic()
    final=WORK/"manifests/catalog.sqlite"
    tmp=final.with_suffix(".building");tmp.unlink(missing_ok=True)
    db=sqlite3.connect(tmp)
    db.executescript("""pragma journal_mode=off; pragma synchronous=off;
    create table records(i integer primary key, key blob not null, pool text not null, tag text not null,
       row_num integer not null, family integer not null, block integer not null, pos integer not null, native_len integer);
    create table families(family integer primary key, root integer, heldout integer, template text);
    create table selections(i integer primary key, selection_order integer, key blob unique);
    """)
    parents=[]; templates={}; inverse=[]; seenimg={}; seenans={}
    def root(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    def join(x,y):
        x=root(x);y=root(y)
        if x!=y:parents[max(x,y)]=min(x,y)
    anchors=[];i=0;census=defaultdict(Counter)
    for e in listing():
        shard_done=json.loads((WORK/"manifests"/(e["tag"]+".json")).read_bytes())
        if shard_done.get("no_image",0):
            census[e["pool"]]["no_image"]+=shard_done["no_image"];continue
        for path in sorted((WORK/"features"/e["tag"]).glob("*.done")):
            prefix=path.with_suffix("");state=json.loads(path.read_bytes())
            buf=prefix.with_suffix(".jsonl.gz").read_bytes()
            if sha(buf)!=state["sha256_manifest"]:raise ValueError(("metadata digest",prefix))
            fidx=0;batch=[]
            for line in gzip.decompress(buf).splitlines():
                rec=json.loads(line);census[e["pool"]][rec["state"]]+=1
                if rec["state"]!="visual_eligible":continue
                if rec["image_count"]!=1:raise ValueError("nonvisual admitted")
                family=rec["template_family"]
                if family not in templates:
                    templates[family]=len(parents);parents.append(len(parents));inverse.append(family)
                g=templates[family]
                for table,key in ((seenimg,rec["image_sha256"][0]),(seenans,rec["group_answer"])):
                    key=bytes.fromhex(key)
                    join(g,table.setdefault(key,g))
                batch.append((i,bytes.fromhex(rec["record_key"]),e["pool"],e["tag"],rec["row_index"],g,state["first"],fidx,rec["seq_len"]))
                if rec.get("anchor"):
                    anchors.append({"i":i,"record_key":rec["record_key"],"pool":e["pool"],"task":rec["task"],"family":g,
                                    "tag":e["tag"],"pos":fidx,"block":state["first"]})
                i+=1;fidx+=1
            if fidx!=state["features"]:raise ValueError(("feature row count",prefix))
            db.executemany("insert into records values(?,?,?,?,?,?,?,?,?)",batch)
        db.commit();print("catalog",e["tag"],i,flush=True)
    raw=json.loads((WORK/"manifests/shards.json").read_bytes())
    for pool in POOLS:
        if sum(census[pool].values())!=sum(x["nrows"] for x in raw if x["pool"]==pool):raise ValueError(("missing rows",pool))
    del seenimg,seenans
    comp=Counter()
    for f,n in db.execute("select family,count(*) from records group by family"):
        comp[root(f)]+=n
    dev=[];held=set();limits={}
    for pool in POOLS:
        chosen,limits[pool]=select_dev(db,pool,anchors,comp,root,inverse)
        dev+=chosen;held.update(root(a["family"]) for a in chosen)
    restore_dev_media(dev)
    ranker=[]
    for pool in POOLS:
        candidates=[r for r in anchors if r["pool"]==pool and root(r["family"]) not in held]
        part=stratum_sample(candidates,128,"42|mixed-ranker|")
        if len(part)!=128:raise ValueError(("ranker count",pool))
        ranker+=part
    db.executemany("insert into families values(?,?,?,?)",((f,root(f),int(root(f) in held),inverse[f]) for f in range(len(parents))))
    db.executescript("""create unique index keys on records(key); create index by_shard on records(tag,row_num);
    create index block_loc on records(tag,block,pos); create index by_family on records(family);
    create view train as select r.* from records r join families f on f.family=r.family where f.heldout=0;""")
    pool_counts=dict(db.execute("select pool,count(*) from train group by pool"))
    n=sum(pool_counts.values());k=(n+5)//10
    for x in (WORK/"data",WORK/"public",WORK/"manifests/mixed",WORK/"logs",WORK/"data/images"):
        x.mkdir(exist_ok=True,parents=True)
    link(WORK/"models",ROOT/"models")
    link(WORK/"public/models.lock.json",ROOT/"public/models.lock.json")
    from contract import clip_text
    for name,samples in (("dev",dev),("256",ranker)):
        enriched=[]
        for a in sorted(samples,key=lambda a:sha(("42|mixed-order|"+a["record_key"]).encode())):
            path=media_path(a)
            row=json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))
            row["support_reason"]=None;row["dataset_id"],row["revision"]=POOLS[row["pool"]]
            row["duplicate_template_group"]=sha(inverse[root(a["family"])].encode())
            h=row["image_sha256"][0];link(WORK/"data/images"/h[:2]/h,path.with_suffix(".image"))
            if name=="256":
                digest=sha(jbytes(["clip-v1-32bd6428",row["record_key"],row["image_sha256"],clip_text(row)]))
                feat=WORK/"data/features"/digest[:2]/(digest+".npz");feat.parent.mkdir(parents=True,exist_ok=True)
                v=np.load(WORK/"features"/a["tag"]/f"{a['block']:08}.npy",mmap_mode="r")[a["pos"]]
                np.savez(feat,feature=v,untruncated_text_tokens=row["clip_text_tokens"])
            enriched.append(row)
        atomic(WORK/"manifests/mixed"/(name+".jsonl"),b"".join(jbytes(r)+b"\n" for r in enriched))
    if {root(a["family"]) for a in dev}&{root(a["family"]) for a in ranker}:raise AssertionError("dev leakage")
    db.commit();db.close();tmp.replace(final)
    with final.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    atomic(mark,jbytes({"census":census,"eligible_before_holdout":i,"holdout_group_rows":i-n,"pool_train":pool_counts,"N":n,"K":k,
                        "dev":len(dev),"ranker_train":len(ranker),"held_components":len(held),"dev_component_caps":limits,
                        "dev_from_public_replay":sum(bool(a.get("restore_native")) for a in dev),"catalog_base_sha256":h,
                        "runtime_s":time.monotonic()-t,"ranker_manifest_sha256":sha((WORK/"manifests/mixed/256.jsonl").read_bytes()),
                        "dev_manifest_sha256":sha((WORK/"manifests/mixed/dev.jsonl").read_bytes())}))
    print(mark.read_text(),flush=True)


if __name__=="__main__":main()
