import hashlib, json, os, sqlite3, subprocess
from pathlib import Path
import pyarrow.parquet as pq
P=Path
def checksum(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def atomic(p,value):
    p=P(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(p)
def plan():
    path=P('configs/shards.json')
    if path.exists():return json.loads(path.read_text())
    pools={}
    for pool in ('janus','vinci'):
        base=P('../configs');snap=json.loads((base/(pool+'.json')).read_text());tree=json.loads((base/(pool+'_tree.json')).read_text())
        files=[dict(pool=pool,path=e['path'],repo=snap['id'],rev=snap['sha'],size=e['size'],sha=e['lfs']['oid']) for e in tree if e['path'].endswith('.parquet')]
        assert len(files)==len([x for x in snap['siblings'] if x['rfilename'].endswith('.parquet')])
        pools[pool]=sorted(files,key=lambda e:(e['size'],e['path']))
    plan=[]
    for i in range(max(map(len,pools.values()))):
        for pool in ('janus','vinci'):
            if i<len(pools[pool]):plan.append(pools[pool][i]|{'id':len(plan)})
    atomic(path,plan);return plan
def dbopen():
    c=sqlite3.connect('index/catalog.sqlite',timeout=60)
    c.executescript("""PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS shards(si INTEGER PRIMARY KEY,pool TEXT,expected INTEGER,done INTEGER DEFAULT 0,feature_path TEXT);
    CREATE TABLE IF NOT EXISTS records(si INTEGER,i INTEGER,k TEXT UNIQUE,tag TEXT,code TEXT,images TEXT,seq INTEGER,a INTEGER,b INTEGER,fi INTEGER,score REAL,sel INTEGER DEFAULT 0,PRIMARY KEY(si,i));
    CREATE TABLE IF NOT EXISTS seen(h TEXT PRIMARY KEY) WITHOUT ROWID;""")
    return c
def local_shard(s):
    wd=P('/dev/shm')/'scalselect_full_sources';wd.mkdir(exist_ok=True)
    p=wd/(str(s['id'])+'.parquet')
    reuse=P('../cache/graphic.parquet')
    if s['pool']=='vinci' and s['path']=='plot2code_graphic.parquet' and reuse.exists():p=reuse
    if not p.exists():
        url=f"https://hf-mirror.com/datasets/{s['repo']}/resolve/{s['rev']}/{s['path']}"
        tmp=p.with_suffix('.part')
        if not tmp.exists() or tmp.stat().st_size!=s['size']:
            args=['curl','-fsSL','--retry','5','--connect-timeout','20','--speed-time','120','--speed-limit','512']
            res=subprocess.run(args+['-C','-','-o',str(tmp),url])
            if res.returncode in (22,33) and tmp.exists():subprocess.run(args+['-o',str(tmp),url],check=True)
            else:res.check_returncode()
        if checksum(tmp)!=s['sha']:
            tmp.unlink();raise IOError('invalid downloaded SHA256 '+s['path'])
        tmp.replace(p)
    elif checksum(p)!=s['sha']:raise IOError('invalid existing source '+str(p))
    return p
def release(p):
    if p.parent==P('/dev/shm/scalselect_full_sources'):p.unlink(missing_ok=True)
def stream(p,start=0):
    pf=pq.ParquetFile(p,memory_map=True);i=0
    for g in range(pf.num_row_groups):
        n=pf.metadata.row_group(g).num_rows
        if i+n<=start:i+=n;continue
        for b in pf.iter_batches(batch_size=16,row_groups=[g],use_threads=False):
            for r in b.to_pylist():
                if i>=start:yield i,r
                i+=1
def unpack(s,i,r):
    if s['pool']=='janus':msgs=r['messages'];images=r['images'] or []
    else:
        msgs=[{'role':'user','content':r['user_content']},{'role':'assistant','content':r['assistant_content']}]
        images=[r['image']] if r['image'] is not None else []
    raw=[v['bytes'] if isinstance(v,dict) else v for v in images]
    if any(not isinstance(b,bytes) for b in raw):raise ValueError('unresolved_image')
    key=digest(compact([s['repo'],s['rev'],s['path'],i]))
    return dict(record_key=key,messages=msgs,images=[hashlib.sha256(b).hexdigest() for b in raw],_image_bytes=raw)
