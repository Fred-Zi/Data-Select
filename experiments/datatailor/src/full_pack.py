"""Materialise only picked records and independent visual dev rows into indexed binary packs."""
import gzip,hashlib,io,json,os,struct,zlib
from pathlib import Path
from full_census import connect,raw_record
from full_features import batch_take
from full_io import PROD,catalog,fetch_shard,release_temp
from full_paths import allocation
from records import dumps,write
from visual_dataset import read_payload
HEADER=struct.Struct("<Q")
PACK_SIZE=256*1024**2
def payload(msgs,blobs,key):
    h=zlib.compress(dumps(dict(record_key=key,messages=msgs,images=[hashlib.sha256(b).hexdigest() for b in blobs],sizes=list(map(len,blobs)))).encode(),3)
    return (HEADER.pack(len(h)),h,*blobs)
def read_row(location):
    name,offset,nbytes=location
    return read_payload(allocation(name,0),offset,nbytes)
def export_index(c):
    path=PROD/"manifests/selected-assets.jsonl.gz";es=catalog()
    query="""select r.record_key,r.sid,r.source_row,r.split,r.nimg,a.pack,a.offset,a.nbytes
             from assets a join records r using(gid) order by r.gid"""
    with gzip.open(str(path)+".tmp","wt") as out:
        for key,sid,row,split,ni,pack,off,nbytes in c.execute(query):
            e=es[sid];out.write(dumps(dict(record_key=key.hex(),source=e["pool"],shard=e["path"],row=row,
                split=split,image_count=ni,pack=pack,offset=off,nbytes=nbytes))+"\n")
    os.replace(str(path)+".tmp",path)
def run():
    if not (PROD/"state/selection.done").exists():raise RuntimeError("selection not complete")
    c=connect();c.execute("create table if not exists assets(gid integer primary key,pack text,offset integer,nbytes integer)")
    c.execute("create index if not exists ix_assets_pack on assets(pack,offset)");c.commit()
    for e in catalog():
        sid=e['id']
        query="""select r.gid,r.source_row,r.record_key,r.imgs,r.answer from records r
            left join picked p on r.gid=p.gid left join assets a on r.gid=a.gid where r.sid=? and a.gid is null
            and (p.gid is not null or r.split='dev') order by r.source_row"""
        wanted={i:(g,k,h,a) for g,i,k,h,a in c.execute(query,(sid,))}
        if not wanted:continue
        path=fetch_shard(e);prefix=f"pack-{sid:02d}-"
        last=c.execute("select pack,max(offset+nbytes) from assets where pack like ? group by pack order by pack desc limit 1",(prefix+"%",)).fetchone()
        segment=int(last[0].split('-')[-1].split('.')[0]) if last else 0;pos=last[1] if last else 0
        fh=None;pending=[]
        def flush():
            if not pending:return
            fh.flush();os.fdatasync(fh.fileno())
            with c:c.executemany("insert into assets values(?,?,?,?)",pending)
            pending.clear()
        try:
            for i,row in batch_take(path,list(wanted)):
                gid,k,imgs,ans=wanted[i];msgs,blobs=raw_record(e,row)
                assert b"".join(hashlib.sha256(b).digest() for b in blobs)==imgs and hashlib.sha256(msgs[-1]['content'].encode()).digest()==ans
                parts=payload(msgs,blobs,k.hex());sz=sum(map(len,parts))
                if pos and pos+sz>PACK_SIZE:
                    if fh:flush();fh.close();fh=None
                    segment+=1;pos=0
                name=f"{prefix}{segment:05d}.bin"
                if fh is None:
                    fp=allocation(name,max(sz,PACK_SIZE))
                    fh=fp.open('r+b' if fp.exists() else 'w+b');fh.truncate(pos);fh.seek(pos)
                for part in parts:fh.write(part)
                pending.append((gid,name,pos,sz));pos+=sz
                if len(pending)>=32:flush()
            flush()
        finally:
            if fh:fh.close()
        release_temp(path)
        print("materialised shard",sid,len(wanted),flush=True)
    k=c.execute("select count(*) from picked").fetchone()[0]
    ndev=c.execute("select count(*) from records where split='dev'").fetchone()[0]
    n,nb=c.execute("select count(*),sum(nbytes) from assets").fetchone()
    if n!=k+ndev:raise ValueError(("missing materialised images",n,k,ndev))
    export_index(c)
    write(PROD/"state/assets.done",dumps(dict(selected_train=k,independent_dev=ndev,packed_bytes=nb)))
if __name__=="__main__":run()

