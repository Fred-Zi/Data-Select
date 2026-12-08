"""Recover the previous run's complete ID set without scanning multi-GB image blobs."""
from catalog import *
def main():
    endfile=R/'manifests/catalog.sqlite'
    if endfile.exists():return
    with gzip.open(SF/'scores/global.jsonl.gz','rt') as f:include={bytes.fromhex(json.loads(line)['record_key']) for line in f}
    dev={bytes.fromhex(json.loads(line)['record_key']) for line in (SF/'manifests/mixed/dev.jsonl').open()}
    assert len(include)==1977834 and len(dev)==64 and not include.intersection(dev)
    parts=read(DATA/'manifests/vinci/source_partitions.json')['partitions'];stops=[p['global_stop'] for p in parts]
    jfiles=sorted((DATA/'JanusCode-800K/data').glob('*.parquet'));vfiles=sorted((DATA/'VinciCoder-1.6M-SFT/train').glob('*.arrow'))
    assert len(jfiles)==22 and len(vfiles)==160
    db=sqlite3.connect(':memory:');db.execute('create table samples(id integer primary key,key blob unique,task text,dev integer,file text,pos integer)')
    off=totalw=0
    for pool,paths in [('janus',jfiles),('vinci',vfiles)]:
        for path in paths:
            file=pool+'_'+path.stem+'.sqlite'
            src=sqlite3.connect('file:'+str(OUT/file)+'?mode=ro',uri=True)
            n,accepted,w=src.execute('select * from census').fetchone();src.close();totalw+=w
            if pool=='janus':
                shard='data/'+path.name;category=pq.read_table(path,columns=['category'])['category'];assert len(category)==n
            count=0
            for pos in range(n):
                if pool=='janus':i=pos
                else:
                    part=parts[bisect.bisect_right(stops,off+pos)];shard=part['file'];i=off+pos-part['global_start']
                key=hashlib.sha256(encode(repo[pool]+[shard,i])).digest()
                if key not in include and key not in dev:continue
                task=category[pos].as_py() if pool=='janus' else Path(shard).stem
                db.execute('insert into samples(key,task,dev,file,pos) values(?,?,?,?,?)',(key,pool+'/'+task,int(key in dev),file,pos));count+=1
            assert count==accepted,(file,count,accepted)
            if pool=='vinci':off+=n
    counts=dict(db.execute('select dev,count(*) from samples group by dev'))
    assert counts=={0:len(include),1:len(dev)} and totalw==197783 and off==1507981
    db.commit();tmp=endfile.with_suffix('.freeze');tmp.unlink(missing_ok=True);disk=sqlite3.connect(tmp);db.backup(disk);disk.close();db.close()
    if not endfile.exists():tmp.replace(endfile)
    print('verified candidate, dev, image witnesses',counts,totalw,flush=True)
if __name__=='__main__':main()
