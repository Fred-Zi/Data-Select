"""Restore selected images and conversations from verified public shards."""
import gzip,io,random,shutil,sqlite3,zlib
from PIL import Image
import pyarrow.parquet as pq
from ppl_data import *
from contract import processor,templates,eligibility,image_path
def media_blob(h,b):
    dest=image_path(h);dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        if sha_file(dest)!=h:raise ValueError('cached media checksum')
        return
    if dest.is_symlink():dest.unlink()
    if shutil.disk_usage(root).free>22*2**30+len(b):
        atomic(dest,b)
    else:
        extra=scratch/'materialized'/h[:2]/h
        if shutil.disk_usage(scratch).free<2*2**30+len(b):raise OSError('selected media storage exhausted')
        atomic(extra,b);dest.symlink_to(extra)
def main():
    sel=read('selected_ids/done.json')
    plan=sqlite3.connect('file:selected_ids/coordinates.sqlite?mode=ro',uri=True)
    db=sqlite3.connect('file:scores/ppl.sqlite?mode=ro',uri=True)
    store=sqlite3.connect('manifests/selected_native.sqlite')
    store.execute('create table if not exists samples(sel integer primary key,key text unique,pool text,raw_zlib blob)')
    store.execute('create table if not exists dev(key text primary key,raw_zlib blob)')
    proc=processor()
    # Biggest source shards first so the temporary media cache grows as raw shards shrink.
    for k in sorted(range(len(shards)),key=lambda x:-shards[x]['size']):
        s=shards[k]
        required={i:(rank,key) for rank,i,key in plan.execute('select sel,row_num,key from selected where shard=?',(k,))}
        for i,key in db.execute('select rowidx,key from scores where subset=2 and shard=?',(k,)):
            assert i not in required;required[i]=(0,key)
        def existing(rank,key):
            q=('select raw_zlib from samples where sel=? and key=?',(rank,key)) if rank else ('select raw_zlib from dev where key=?',(key,))
            got=store.execute(*q).fetchone()
            if not got:return False
            row=json.loads(zlib.decompress(got[0]))
            return all(image_path(h).is_file() for h in row['image_sha256'])
        want={i:v for i,v in required.items() if not existing(*v)}
        if not want:continue
        p=get_shard(k,s);pf=pq.ParquetFile(p);offset=0
        for batch in pf.iter_batches(batch_size=48,use_threads=False):
            with store:
                for j in range(batch.num_rows):
                    if offset+j not in want:continue
                    i=offset+j;rank,key=want.pop(i)
                    raw=batch.slice(j,1).to_pylist()[0]
                    if s['pool']=='janus':
                        msgs=raw['messages'];blobs=[im['bytes'] for im in raw['images']];task=raw['category']
                    else:
                        msgs=[dict(role='user',content=raw['user_content']),dict(role='assistant',content=raw['assistant_content'])];blobs=[raw['image']];task=Path(s['shard_path']).stem
                    hs=[sha(b) for b in blobs]
                    assert len(hs)==1 and key==sha(jbytes([*sources[s['pool']],s['shard_path'],i]))
                    score=db.execute('select n,image_sha,answer_sha from scores where key=?',(key,)).fetchone()
                    assert score[1:]==(hs[0],sha(msgs[-1]['content'].encode()))
                    media_blob(hs[0],blobs[0])
                    row=dict(record_key=key,pool=s['pool'],task=task,image_sha256=hs,messages=msgs,shard_path=s['shard_path'],row_index=i)
                    row.update(eligibility(row,proc));assert row['gt_tokens']==score[0]
                    val=zlib.compress(jbytes(row),3)
                    if rank:store.execute('insert or replace into samples values(?,?,?,?)',(rank,key,s['pool'],val))
                    else:store.execute('insert or replace into dev values(?,?)',(key,val))
            offset+=batch.num_rows
            if not want:break
        assert not want
        p.unlink()
        print('materialized',s['shard_path'],flush=True)
    n=sel['K'];assert store.execute('select count(*) from samples').fetchone()[0]==n
    dev=[zlib.decompress(v) for v, in store.execute('select raw_zlib from dev order by key')]
    assert len(dev)==64;atomic(root/'manifests/mixed/dev.jsonl',b'\n'.join(dev)+b'\n')
    seq=list(range(1,n+1));random.Random(42).shuffle(seq)
    atomic(root/'manifests/train_order.json',jbytes(seq))
    write('manifests/train_ready.json',dict(mode='one_epoch',distinct_sft_ids=n,updates=(n+15)//16,last_batch=n%16 or 16,ordered_id_sha256=sha(jbytes(seq))))
if __name__=='__main__':main()
