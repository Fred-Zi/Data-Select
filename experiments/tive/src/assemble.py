import time,sqlite3
from catalog import SF,DATA,R,OUT,read
expected=sorted(['janus_'+__import__('pathlib').Path(e['shard_path']).stem+'.sqlite' for e in read(SF/'manifests/shards.json') if e['pool']=='janus']
                +['vinci_'+p.stem+'.sqlite' for p in (DATA/'VinciCoder-1.6M-SFT/train').glob('*.arrow')])
final=R/'manifests/catalog.sqlite'
assert len(expected)==182
while not all((OUT/f).exists() for f in expected) and not final.exists():time.sleep(5)
if not final.exists():
    tmp=final.with_suffix('.assembled');tmp.unlink(missing_ok=True)
    db=sqlite3.connect(tmp);db.execute('create table samples(id integer primary key,key blob unique,task text,dev integer,file text,pos integer)')
    verified=0
    for name in expected:
        src=sqlite3.connect('file:'+str(OUT/name)+'?mode=ro',uri=True)
        verified+=src.execute('select witnesses from census').fetchone()[0]
        db.executemany('insert into samples(key,task,dev,file,pos) values(?,?,?,?,?)',((k,t,d,name,i) for i,k,t,d in src.execute('select pos,key,task,dev from rows order by pos')));src.close()
    counts=dict(db.execute('select dev,count(*) from samples group by dev'));assert counts=={0:1977834,1:64} and verified==197783,(counts,verified)
    db.commit();db.close()
    if not final.exists():tmp.replace(final)
    print('Frozen source identities verified',counts,verified,flush=True)
