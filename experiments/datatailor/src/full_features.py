import collections,hashlib,io,json,os,time,resource,traceback
from pathlib import Path
import numpy as np,torch
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from full_census import connect,raw_record
from full_io import PROD,catalog,fetch_shard,release_temp,local_path,NDATA
from full_paths import allocation
from records import load_proc,encode,lines,write,dumps
from features import load_model,feature_path
from feature_concurrency import extract

def batch_take(path,indexed,bs=32):
    """Return just the indexed rows, with absolute shard-local positions."""
    reader=pq.ParquetFile(path);idx=np.asarray(indexed,dtype=np.int64)
    pos=0;off=0
    for group in range(reader.num_row_groups):
        end=off+reader.metadata.row_group(group).num_rows
        if pos==len(idx):break
        if idx[pos]>=end:off=end;continue
        for batch in reader.iter_batches(batch_size=bs,row_groups=[group]):
            limit=off+batch.num_rows
            stop=np.searchsorted(idx,limit,'left')
            if stop>pos:
                coords=idx[pos:stop]
                vals=batch.take(pa.array(coords-off)).to_pylist()
                for i,row in zip(coords,vals):yield int(i),row
            pos=stop;off=limit
            if pos==len(idx):break
        if pos==len(idx):break
    if pos!=len(idx):raise ValueError(("missing source coordinate",pos,len(idx)))

def run():
    db=connect()
    if not (PROD/"state/split.done").exists():raise ValueError("unfrozen population")
    db.executescript("""
    create table if not exists feats(gid integer primary key,sid integer,slot integer,info real not null,tau real not null,seconds real,reused integer);
    create index if not exists feat_shard on feats(sid,slot);
    """);db.commit()
    refs={}
    for pool in ("janus","vinci"):
        p=Path(f"manifests/{pool}/10000.jsonl")
        if p.exists() and os.environ.get("DT_REUSE_DIAGNOSTIC","1")=="1":
            for r in lines(p):
                if r["image_count"]:refs[r["record_key"]]=(r["answer_sha256"],r["image_sha256"],r["audit"]["length"])
    cfg=PROD/"configs/run.json"
    settings=json.loads(cfg.read_text()) if cfg.exists() else {}
    limit=settings.get("feature_overlap_max_tokens",0)
    depth=settings.get("feature_spectrum_streams",1)
    if (PROD/"state/feature-concurrency-fallback.json").exists():limit,depth=6400,1
    print("feature overlap token limit and spectral streams",limit,depth,flush=True)
    proc=load_proc();model=load_model();lm=model.model.language_model;state={}
    def pre(mod,args):state["pre"]=args[0]
    def post(mod,args,out):state["last"]=out
    hooks=[lm.norm.register_forward_pre_hook(pre),lm.layers[-1].register_forward_hook(post)]
    es=catalog()
    # Release this experiment's verified re-downloadable source cache after each shard,
    # retaining its lock. The selected training subset will be materialised after ranking.
    es.sort(key=lambda e:(not local_path(e).exists(),e["id"]))
    with torch.inference_mode():
        distributed=os.environ.get("DT_LOCAL_RANGES")=="1"
        if distributed:
            from local_chunks import next_ranges
            tasks=next_ranges()
        else:tasks=((e,0,-1,None) for e in es)
        for e,start,end,capacity in tasks:
            sid=e["id"];key=f"features-shard-{sid:02d}.bf16"
            raw=db.execute("select gid,source_row,record_key,length,answer,imgs from records where sid=? and split='train' order by source_row limit ? offset ?",(sid,end-start if distributed else -1,start)).fetchall()
            if not raw:continue
            capacity=len(raw) if capacity is None else capacity
            fp=allocation(key,capacity*NDATA*2)
            prior={g for (g,) in db.execute("select gid from feats where sid=? and slot>=? and slot<?",(sid,start,end if distributed else capacity))}
            if prior and (not fp.exists() or fp.stat().st_size!=capacity*NDATA*2):raise IOError("missing committed feature store")
            if len(prior)==len(raw):continue
            vec=np.memmap(fp,dtype='<u2',mode='r+' if fp.exists() else 'w+',shape=(capacity,NDATA))
            wanted={idx:(slot,g,h,ln,ans,imgs) for slot,(g,idx,h,ln,ans,imgs) in enumerate(raw,start) if g not in prior}
            path=None if distributed else fetch_shard(e);cnt=0;pending=[];t0=time.monotonic()
            def commit():
                if not pending:return
                vec.flush()
                with db:db.executemany("insert into feats values(?,?,?,?,?,?,?)",pending)
                pending.clear()
            def prepare(item):
                idx,row=item
                began=time.monotonic();slot,g,h,ln,ans,imgs=wanted[idx];k=h.hex()
                pilot=feature_path(e["pool"],k)
                image_hashes=[imgs[i:i+32].hex() for i in range(0,len(imgs),32)]
                if refs.get(k)==(ans.hex(),image_hashes,ln) and pilot.exists():
                    with np.load(pilot) as f:
                        assert int(f["length"])==ln
                        v=torch.from_numpy(f["feature"]).to(torch.bfloat16).view(torch.uint16).numpy()
                        info=float(f["info"]);tau=float(f["tau"])
                    return (g,slot,k,began,1),None,(v,info,tau)
                else:
                    msgs,blobs=raw_record(e,row)
                    if hashlib.sha256(msgs[-1]["content"].encode()).digest()!=ans:raise ValueError(("answer mismatch",k))
                    if [hashlib.sha256(b).hexdigest() for b in blobs]!=image_hashes:raise ValueError(("image hash mismatch",k))
                    images=[]
                    for b in blobs:
                        with Image.open(io.BytesIO(b)) as im:images.append(im.convert("RGB"))
                    inp,labels,a=encode(proc,{"messages":msgs},images=images)
                    if a["length"]!=ln:raise ValueError(("full processor/census mismatch",k,a["length"],ln))
                    return (g,slot,k,began,0),inp,None
            def forward(inp):
                model.model(**{key:value.to("cuda") for key,value in inp.items()},use_cache=False)
                assert state["pre"].data_ptr()==state["last"].data_ptr()
                x=state["pre"][0]
                assert x.dtype==torch.bfloat16 and x.shape==(inp["input_ids"].shape[1],NDATA)
                state.clear();return x
            if distributed:
                from local_index import rows
                source=rows(e,list(wanted))
            else:source=batch_take(path,list(wanted))
            for (g,slot,k,began,reuse),(v,info,tau) in extract(source,prepare,forward,limit,depth):
                if not np.isfinite(info+tau) or tau<=0:raise ValueError(("undefined feature",k))
                vec[slot]=v
                pending.append((g,sid,slot,float(np.float32(info)),float(np.float32(tau)),time.monotonic()-began,reuse))
                cnt+=1
                if len(pending)>=8:commit()
                if cnt%128==0:print("visual-features",sid,len(prior)+cnt,len(raw),round(time.monotonic()-t0,1),int(torch.cuda.max_memory_allocated()),flush=True)
            commit();del vec
            if db.execute("select count(*) from feats where sid=? and slot>=? and slot<?",(sid,start,end if distributed else capacity)).fetchone()[0]!=len(raw):raise ValueError("incomplete shard features")
            if distributed:
                print("finished range",sid,start,end,flush=True);continue
            release_temp(path)
            cached=local_path(e)
            if os.environ.get("DT_EVICT_PUBLIC_CACHE","1")=="1" and cached.exists() and Path(str(cached)+".lock.json").exists():
                cached.unlink();Path(str(cached)+".ranges").unlink(missing_ok=True)
            print("finished features shard",sid,len(raw),flush=True)
    for hook in hooks:hook.remove()
    if distributed:return
    total=db.execute("select count(*) from feats").fetchone()[0]
    assert total==db.execute("select count(*) from records where split='train'").fetchone()[0]
    write(PROD/"state/features.done",dumps(dict(count=total,peak_cuda=torch.cuda.max_memory_allocated(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
if __name__=="__main__":
    try:
        run()
    except torch.OutOfMemoryError:
        write(PROD/"state/feature-concurrency-fallback.json",dumps(dict(reason="CUDA out of memory",restart_token_limit=6400,restart_spectral_streams=1)))
        raise

