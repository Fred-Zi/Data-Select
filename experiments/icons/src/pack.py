"""Stream native examples by frozen IDs; fall back to memory-mapped public Arrow sources."""
import bisect, functools, hashlib, json, re, sqlite3,struct,zlib
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from plan import R,M,B

DATA=R.parent/'data'
POOL=json.loads((M/'pool.json').read_bytes())
PART=json.loads((DATA/'manifests/vinci/source_partitions.json').read_bytes())['partitions']
STOPS=[e['global_stop'] for e in PART]
REPAIRS=json.loads((DATA/'manifests/vinci/source_overrides.json').read_bytes())

@functools.lru_cache(maxsize=6)
def arrow(path):
    return pa.ipc.open_stream(pa.memory_map(str(path),'r')).read_all()

@functools.lru_cache(maxsize=1)
def janus_frame(path,group):
    return pq.ParquetFile(path).read_row_group(group,columns=['messages','images','category'],use_threads=False)

def fetch(db,i,files):
    name,pos,key,task=db.execute('select file,pos,key,task from samples where id=?',(int(i),)).fetchone()
    native=R/'native'/name
    witness=None
    if native.exists():
        if name not in files:files[name]=sqlite3.connect(f'file:{native}?mode=ro&immutable=1',uri=True)
        k,meta,im=files[name].execute('select key,meta,media from rows where pos=?',(pos,)).fetchone()
        info=json.loads(zlib.decompress(meta));assert k==key and info['key']==key.hex()
        if im is not None and 'messages' in info:return meta,im
        witness=info.get('img_sha')
    ds,stem=Path(name).stem.split('_',1)
    if ds=='vinci':
        fn=stem+'.arrow';path=Path(REPAIRS.get(fn,{}).get('replacement',DATA/'VinciCoder-1.6M-SFT/train'/fn))
        raw=arrow(path).slice(pos,1).to_pylist()[0]
        # The public split ID enumerates Janus (803101) before Vinci. Verify every coordinate by hash.
        glob=int(i)-803101;part=PART[bisect.bisect_right(STOPS,glob)]
        shard=part['file'];offset=glob-part['global_start']
        msgs=[dict(role='user',content=raw['user_content']),dict(role='assistant',content=raw['assistant_content'])];media=raw['image']
    else:
        shard='data/'+stem+'.parquet';offset=pos;path=DATA/'JanusCode-800K'/shard
        pf=pq.ParquetFile(path);g=0;j=pos
        while j>=pf.metadata.row_group(g).num_rows:j-=pf.metadata.row_group(g).num_rows;g+=1
        raw=janus_frame(path,g).slice(j,1).to_pylist()[0];msgs=raw['messages'];(img,)=raw['images'];media=img['bytes']
    identity=json.dumps(POOL['sources'][ds]+[shard,offset],separators=(',',':')).encode()
    assert hashlib.sha256(identity).digest()==key and media and msgs[-1]['role']=='assistant'
    if witness:assert hashlib.sha256(media).hexdigest()==witness
    row=dict(key=key.hex(),messages=msgs,pool=ds,task=task,shard=shard,row=offset)
    return zlib.compress(json.dumps(row,ensure_ascii=False,separators=(',',':')).encode(),1),media

@functools.lru_cache(maxsize=64)
def native_index(pool,stem):
    index=DATA/'manifests'/pool/'files'/(stem+'.sqlite')
    return sqlite3.connect(f'file:{index}?mode=ro&immutable=1',uri=True)

def audit_bytes(db,i,meta,blob):
    filename,pos=db.execute('select file,pos from samples where id=?',(int(i),)).fetchone()
    pool,stem=Path(filename).stem.split('_',1)
    stored=native_index(pool,stem).execute('select code_hash,images_json from records where row_index=?',(pos,)).fetchone()
    row=json.loads(zlib.decompress(meta))
    answer='\n'.join(m['content'] for m in row['messages'] if m['role']=='assistant').replace('\r\n','\n').strip()
    fence=re.fullmatch(r'```[^\n]*\n(.*?)\n?```',answer,re.S)
    code=(fence[1] if fence else answer).strip()
    images=json.loads(stored[1]);assert len(images)==1
    assert stored[0]==hashlib.sha256(code.encode()).hexdigest() and images[0]['sha256']==hashlib.sha256(blob).hexdigest(),(pool,stem,pos)

def pack(stage,block,out):
    order=np.load(M/(stage+'.npy'),mmap_mode='r')[block*B:(block+1)*B];assert len(order)
    db=sqlite3.connect(f'file:{M}/design.sqlite?mode=ro&immutable=1',uri=True);files={}
    try:
        with out.open('wb') as f:
            f.write(b'ICONS1')
            for i in order:
                meta,img=fetch(db,i,files);audit_bytes(db,i,meta,img)
                f.write(struct.pack('<QII',i,len(meta),len(img)));f.write(meta);f.write(img)
    finally:
        for file in files.values():file.close()
        db.close()
