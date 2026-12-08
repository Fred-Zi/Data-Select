"""Full public visual census: one deterministic row coordinate for every source row."""
import argparse, base64, collections, concurrent.futures, hashlib, io, json, os, re, sqlite3, time
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from full_io import PROD,catalog,fetch_shard,local_path,release_temp
from records import digest,dumps,load_proc,pieces,encode
from scan import normalize,template
DB=PROD/"state/corpus.sqlite"
class Reject(ValueError):pass
def connect():
    c=sqlite3.connect(DB,timeout=90)
    c.execute("pragma journal_mode=WAL");c.execute("pragma busy_timeout=90000")
    return c
def schema(c):
    c.executescript("""
    CREATE TABLE IF NOT EXISTS records (
      gid INTEGER PRIMARY KEY, sid INTEGER NOT NULL, source_row INTEGER NOT NULL, record_key BLOB NOT NULL,
      status TEXT NOT NULL, nimg INTEGER NOT NULL DEFAULT 0, roles TEXT, turns INTEGER,
      length INTEGER, supervised INTEGER, family BLOB, code BLOB, answer BLOB, normcode BLOB, imgs BLOB, image_order TEXT,
      group_id INTEGER, split TEXT
    );
    CREATE INDEX IF NOT EXISTS records_shard ON records(sid,source_row);
    CREATE TABLE IF NOT EXISTS cursor (sid INTEGER PRIMARY KEY, next_row INTEGER NOT NULL, complete INTEGER NOT NULL);
    """);c.commit()
def hashes(raw):return hashlib.sha256(raw.encode() if isinstance(raw,str) else raw).digest()
def raw_record(e,row):
    if e["pool"]=="janus":
        msgs=row["messages"];pics=row["images"] or []
    else:
        msgs=[dict(role="user",content=row["user_content"]),dict(role="assistant",content=row["assistant_content"])]
        pics=row["image"]
        pics=[] if pics is None else pics if isinstance(pics,list) else [pics]
    if not pics:raise Reject("no-image")
    if not msgs or any(not isinstance(m,dict) or m.get("role") not in ("user","assistant","system") or not isinstance(m.get("content"),str) for m in msgs):
        raise Reject("invalid-native-message")
    if msgs[-1]["role"]!="assistant" or not msgs[-1]["content"].strip():raise Reject("missing-final-assistant")
    if not any(m["role"]=="user" for m in msgs):raise Reject("missing-user")
    if sum(m["content"].count("<image>") for m in msgs)!=len(pics):raise Reject("placeholder-count")
    blobs=[]
    for v in pics:
        b=v.get("bytes") if isinstance(v,dict) else v
        if isinstance(b,str):
            try:b=base64.b64decode(b.split(",",1)[-1],validate=True)
            except Exception:raise Reject("missing-public-image-bytes") from None
        if not isinstance(b,bytes) or not b:raise Reject("missing-public-image-bytes")
        blobs.append(b)
    return msgs,blobs
def examine(proc,e,row):
    msgs,blobs=raw_record(e,row);counts=[];ids=[]
    for b in blobs:
        try:
            with Image.open(io.BytesIO(b)) as im:
                w,h=im.size
                n=proc.image_processor.get_number_of_image_patches(h,w,{})//(proc.image_processor.merge_size**2)
                if not 64<=n<=1024:raise Reject("processor-image-budget")
                im.load()
        except (OSError,Image.DecompressionBombError,ValueError) as ex:
            raise Reject("invalid-image-or-grid-"+type(ex).__name__) from None
        counts.append(n);ids.append(hashes(b))
    gt=msgs[-1]["content"]
    blocks=re.findall(r"\x60\x60\x60[^\n]*\n(.*?)\x60\x60\x60",gt,re.S)
    code="\n".join(blocks) if blocks else gt
    roles=",".join(m["role"] for m in msgs);nturn=sum(m["role"]=="assistant" for m in msgs)
    rowdict=dict(messages=msgs)
    native=pieces(rowdict)
    full=proc.apply_chat_template(native,tokenize=False,add_generation_prompt=False)
    prefix=proc.apply_chat_template(native[:-1],tokenize=False,add_generation_prompt=True)
    if full!=prefix+gt+"<|im_end|>\n":raise Reject("rendered-assistant-boundary")
    usr=next(m["content"] for m in msgs if m["role"]=="user")
    return (full,prefix,len(blobs),sum(counts)-len(counts),roles,nturn,bytes.fromhex(template(msgs)),hashes(code),hashes(gt),hashes(normalize(code)),b"".join(ids),"image-first" if usr.lstrip().startswith("<image>") else "text-first")
def scan(c,e,offset,nrows,proc,threads):
    cur=c.execute("select next_row,complete from cursor where sid=?",(e["id"],)).fetchone()
    if cur and cur[1]:return
    start=cur[0] if cur else 0
    path=fetch_shard(e);reader=pq.ParquetFile(path);assert reader.metadata.num_rows==nrows
    torchpad=proc.tokenizer.convert_tokens_to_ids("<|image_pad|>");eos=proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    idx=0;last_report=start;nt=time.monotonic()
    def worker(row):
        try:return examine(proc,e,row)
        except Reject as err:return str(err)
    for group in range(reader.num_row_groups):
        gsize=reader.metadata.row_group(group).num_rows
        if idx+gsize<=start:idx+=gsize;continue
        for batch in reader.iter_batches(batch_size=64,row_groups=[group]):
            if idx+batch.num_rows<=start:idx+=batch.num_rows;continue
            skip=max(0,start-idx);items=batch.slice(skip).to_pylist();idx+=skip
            checked=list(threads.map(worker,items))
            good=[x for x in checked if not isinstance(x,str)]
            full_ids=iter(proc.tokenizer([x[0] for x in good],add_special_tokens=False,verbose=False).input_ids if good else [])
            pref_ids=iter(proc.tokenizer([x[1] for x in good],add_special_tokens=False,verbose=False).input_ids if good else [])
            data=[]
            for x in checked:
                base=(offset+idx,e["id"],idx,hashes(dumps([e["repo"],e["rev"],e["path"],idx])))
                idx+=1
                if isinstance(x,str):data.append(base+(x,0)+(None,)*10);continue
                ids=next(full_ids);pr=next(pref_ids)
                _,_,ni,extra,roles,nturn,fam,code,answer,nd,imgs,order=x
                status="eligible"
                if ids[:len(pr)]!=pr or ids.count(torchpad)!=ni or pr.count(torchpad)!=ni or ids[-2]!=eos:status="token-boundary-or-grid"
                length=len(ids)+extra;sup=len(ids)-len(pr)-1
                if sup<2:status="empty-supervision"
                if length>32768:status="over-32768"
                data.append(base+(status,ni,roles,nturn,length,sup,fam,code,answer,nd,imgs,order))
            with c:
                c.executemany("insert into records(gid,sid,source_row,record_key,status,nimg,roles,turns,length,supervised,family,code,answer,normcode,imgs,image_order) values("+",".join(["?"]*16)+")",data)
                c.execute("insert or replace into cursor values(?,?,?)",(e["id"],idx,0))
            if idx-last_report>=5000:
                print("census",e["pool"],e["path"],idx,nrows,"rows/s",round((idx-start)/max(0.01,time.monotonic()-nt),1),flush=True);last_report=idx
    assert idx==nrows
    with c:c.execute("insert or replace into cursor values(?,?,1)",(e["id"],nrows))
    release_temp(path);print("complete census shard",e["pool"],e["path"],nrows,flush=True)
def run():
    c=connect();schema(c);proc=load_proc()
    import torch
    torch.set_num_threads(1)
    sizes={x["shard_id"]:x["rows"] for x in json.load(open(PROD/"manifests/footer-summary.json"))}
    es=catalog();offsets={};off=0
    for e in es:offsets[e["id"]]=off;off+=sizes[e["id"]]
    # Census already-verified local shards first. Global IDs use the immutable original catalog order.
    es.sort(key=lambda e:(not local_path(e).exists(),e["size"],e["id"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as threads:
        for e in es:scan(c,e,offsets[e["id"]],sizes[e["id"]],proc,threads)
    assert c.execute("select count(*) from records").fetchone()[0]==off
    c.execute("pragma wal_checkpoint(truncate)")
    from records import write
    write(PROD/"state/census.done",dumps(dict(rows=off,shards=len(es),status=dict(c.execute("select status,count(*) from records group by status")))))
if __name__=="__main__":run()

