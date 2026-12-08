"""Lazily cache native Janus row groups while preserving every message and original image bytes."""
import bisect,hashlib,json,sqlite3,zlib,os
from functools import lru_cache
from pathlib import Path
import pyarrow.parquet as pq
from catalog import DATA,OUT,encode
@lru_cache(maxsize=32)
def source(filename):
    f=pq.ParquetFile(DATA/'JanusCode-800K/data'/filename);stops=[];n=0
    for i in range(f.num_row_groups):n+=f.metadata.row_group(i).num_rows;stops.append(n)
    return f,stops
def read_row(filename,pos,meta):
    src,stops=source(filename);group=bisect.bisect_right(stops,pos);off=stops[group-1] if group else 0
    root=OUT/'rowgroups';root.mkdir(exist_ok=True);dst=root/(filename+'.'+str(group)+'.sqlite')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.part');tmp.unlink(missing_ok=True)
        db=sqlite3.connect(tmp);db.execute('pragma journal_mode=off');db.execute('pragma synchronous=off')
        db.execute('create table payload(pos integer primary key,task text,msg blob,image blob)')
        for batch in src.iter_batches(batch_size=32,row_groups=[group],columns=['category','images','messages'],use_threads=False):
            for row in batch.to_pylist():
                images=row['images'] or []
                if len(images)==1 and images[0].get('bytes'):
                    db.execute('insert into payload values(?,?,?,?)',(off,row['category'],zlib.compress(encode(row['messages']),1),images[0]['bytes']))
                off+=1
        assert off==stops[group];db.commit();db.close();tmp.replace(dst)
    c=sqlite3.connect('file:'+str(dst)+'?mode=ro',uri=True)
    task,msg,blob=c.execute('select task,msg,image from payload where pos=?',(pos,)).fetchone();c.close()
    assert meta['task']==task and hashlib.sha256(blob).hexdigest()==meta.pop('img_sha')
    meta['messages']=json.loads(zlib.decompress(msg))
    expected=meta.pop('dev_msgs_sha',None)
    if expected:assert hashlib.sha256(encode(meta['messages'])).hexdigest()==expected
    return meta,blob
