"""Rebuild exactly the frozen visual keys from the public native bytes, ignoring prior scores."""
import bisect, collections, gzip, hashlib, json, os, sqlite3, zlib
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

R=Path(__file__).resolve().parents[1]
DATA=R.parent/'data'
SF=R.parent/'self_filter_autodl/combined'
OUT=R/'native'
OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def encode(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
repo={'janus':['QiushiSun/JanusCode-800K','85d0a762853d98ddeca92e2de64189063809c010'],'vinci':['DocTron-Hub/VinciCoder-1.6M-SFT','974a038fb6f695e7a935112d4df430926fc468b3']}
def main():
    include=set()
    with gzip.open(SF/'scores/global.jsonl.gz','rt') as f:
        for line in f:include.add(bytes.fromhex(json.loads(line)['record_key']))
    frozen=read(SF/'manifests/frozen.json')
    assert len(include)==frozen['N']
    dev={bytes.fromhex(x['record_key']):x for x in map(json.loads,(SF/'manifests/mixed/dev.jsonl').open())}
    assert not include.intersection(dev) and len(dev)==64
    witnesses={}
    with gzip.open(SF/'manifests/train_visual_index.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);witnesses[bytes.fromhex(x['record_key'])]=bytes.fromhex(x['image_sha256'])
    partitions=read(DATA/'manifests/vinci/source_partitions.json')['partitions']
    stops=[v['global_stop'] for v in partitions]
    repairs=read(DATA/'manifests/vinci/source_overrides.json')
    shards=read(SF/'manifests/shards.json')
    allfiles=[('janus',DATA/'JanusCode-800K'/e['shard_path']) for e in shards if e['pool']=='janus']
    allfiles+= [('vinci',Path(repairs.get(f.name,{}).get('replacement',f))) for f in sorted((DATA/'VinciCoder-1.6M-SFT/train').glob('*.arrow'))]
    lane=os.environ.get('TIVE_CATALOG_LANE')
    starts={};offset=0
    for pp,path in allfiles:
        if pp=='vinci':
            starts[path.stem]=offset
            offset+=read(DATA/'manifests/vinci/files'/(path.stem+'.complete.json'))['rows']
    assert offset==stops[-1]
    if lane in ('0','1'):
        allfiles=list(reversed([x for x in allfiles if x[0]=='vinci'][int(lane)::2]))
    elif lane=='janus':
        allfiles=list(reversed([x for x in allfiles if x[0]=='janus']))
    globalpos=0
    for pool,path in allfiles:
        if pool=='vinci':globalpos=starts[path.stem]
        name=pool+'_'+path.stem;done=OUT/(name+'.sqlite')
        if done.exists():
            db=sqlite3.connect(done);count=db.execute('select n from census').fetchone()[0];db.close()
            if pool=='vinci':globalpos+=count
            continue
        tmp=done.with_suffix('.'+lane+'.building' if lane else '.building');tmp.unlink(missing_ok=True)
        db=sqlite3.connect(tmp);db.execute('pragma journal_mode=off');db.execute('pragma synchronous=off')
        db.execute('create table rows(pos integer primary key,key blob unique,task text,dev integer,meta blob,media blob)')
        db.execute('create table census(n integer, selected integer, witnesses integer)')
        count=accepted=verified=0
        if pool=='janus':
            shard='data/'+path.name
            entry=next(e for e in shards if e['pool']==pool and e['shard_path']==shard)
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==entry['sha256'],path
            batches=pq.ParquetFile(path).iter_batches(batch_size=48,use_threads=False)
        else:
            source=pa.memory_map(str(path));batches=pa.ipc.open_stream(source)
        for batch in batches:
            for a in range(0,len(batch),64):
                records=[]
                for row in batch.slice(a,64).to_pylist():
                    pos=count;count+=1
                    if pool=='janus':
                        rownum=pos;task=row['category']
                    else:
                        part=partitions[bisect.bisect_right(stops,globalpos)]
                        shard=part['file'];rownum=globalpos-part['global_start'];globalpos+=1;task=Path(shard).stem
                    key=hashlib.sha256(encode(repo[pool]+[shard,rownum])).digest()
                    isdev=key in dev
                    if key not in include and not isdev:continue
                    if pool=='janus':
                        msgs=row['messages'];(im,)=row['images'];im=im['bytes']
                    else:
                        msgs=[{'role':'user','content':row['user_content']},{'role':'assistant','content':row['assistant_content']}];im=row['image']
                    assert im and msgs[-1]['role']=='assistant'
                    if key in witnesses:
                        assert hashlib.sha256(im).digest()==witnesses[key],(shard,rownum)
                        verified+=1
                    if isdev:assert sha(im)==dev[key]['image_sha256'][0] and msgs==dev[key]['messages']
                    meta=zlib.compress(encode(dict(key=key.hex(),messages=msgs,pool=pool,task=task,shard=shard,row=rownum)),1)
                    records.append((pos,key,pool+'/'+task,int(isdev),meta,im));accepted+=1
                db.executemany('insert into rows values(?,?,?,?,?,?)',records)
        db.execute('insert into census values(?,?,?)',(count,accepted,verified));db.commit();db.close();tmp.replace(done)
        if pool=='vinci':source.close()
        print(name,count,accepted,verified,flush=True)
    if lane:return
    assert globalpos==stops[-1]
    ind=R/'manifests/catalog.sqlite';tmp=ind.with_suffix('.part');tmp.unlink(missing_ok=True)
    db=sqlite3.connect(tmp);db.execute('create table samples(id integer primary key,key blob unique,task text,dev integer,file text,pos integer)')
    nw=0
    for f in sorted(OUT.glob('*.sqlite')):
        src=sqlite3.connect(f);nw+=src.execute('select witnesses from census').fetchone()[0]
        db.executemany('insert into samples(key,task,dev,file,pos) values(?,?,?,?,?)',((k,t,d,f.name,i) for i,k,t,d in src.execute('select pos,key,task,dev from rows order by pos')))
        src.close()
    assert nw==len(witnesses) and db.execute('select count(*) from samples where dev=0').fetchone()[0]==len(include)
    assert db.execute('select count(*) from samples where dev=1').fetchone()[0]==len(dev)
    db.commit();db.close();tmp.replace(ind)
    print('verified full frozen pool',len(include),len(dev),nw,flush=True)
if __name__=='__main__':main()
