import concurrent.futures as cf,hashlib,json,os,sqlite3,zlib,io,shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from layout import R,SHARDS,FLAGS,K,key,MEM
from contract import eligibility,processor,image_path
os.chdir(R);ds=R/'data';ds.mkdir(exist_ok=True)
def make_row(i,n,x,p):
 if SHARDS[i]['pool']=='janus':
  msgs=x['messages'];assert len(x['images'])==1;img=x['images'][0]['bytes']
 else:
  msgs=[{'role':'user','content':x['user_content']},{'role':'assistant','content':x['assistant_content']}];img=x['image']
 h=hashlib.sha256(img).hexdigest();path=image_path(h);path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  tmp=path.with_suffix('.'+str(n)+'.part');tmp.write_bytes(img);tmp.replace(path)
 rec=dict(record_key=key(i,n),pool=SHARDS[i]['pool'],shard=i,row=int(n),image_sha256=[h],messages=msgs)
 rec.update(eligibility(rec,p));assert 0<rec['gt_tokens']<rec['seq_len']<=32768
 return rec
def main():
 pack=np.load(R/'selected_ids/selected.npz');shards,rows=pack['shard'],pack['row'];assert len(shards)==K
 MEM.unlink(missing_ok=True)  # The verified per-block features remain on the data volume.
 p=processor()
 for i,s in enumerate(SHARDS):
  want={int(rows[v]):int(v) for v in np.flatnonzero(shards==i)}
  want.update({int(n):-1-int(n) for n in np.where(FLAGS[str(i)]==2)[0]})
  if not want:continue
  target=ds/f'{i:02}.sqlite'
  if target.exists():continue
  raw=R/'raw'/f'{i:02}.parquet';assert raw.with_suffix('.parquet.verified').read_text()==s['sha256']
  tmp=target.with_suffix('.building');tmp.unlink(missing_ok=True);conn=sqlite3.connect(tmp)
  conn.execute('create table samples(pos integer primary key, key text unique, length integer, gt integer, raw blob not null)')
  pf=pq.ParquetFile(raw);cursor=0
  with cf.ThreadPoolExecutor(6) as workers:
   for batch in pf.iter_batches(batch_size=128):
    ids=[n for n in range(cursor,cursor+len(batch)) if n in want]
    if ids:
     vals=batch.to_pylist()
     for r in workers.map(lambda n:make_row(i,n,vals[n-cursor],p),ids):
      conn.execute('insert into samples values(?,?,?,?,?)',(want[r['row']],r['record_key'],r['seq_len'],r['gt_tokens'],zlib.compress(json.dumps(r,ensure_ascii=False).encode(),1)))
    cursor+=len(batch)
  conn.commit();assert conn.execute('select count(*) from samples').fetchone()[0]==len(want);conn.close();tmp.replace(target)
  print('materialized',i,len(want),flush=True)
  # Drop only our verified, regenerable public download once selected rows are durable.
  if shutil.disk_usage(R).free<40*2**30:
   raw.unlink();raw.with_suffix('.parquet.verified').unlink()
if __name__=='__main__':main()
