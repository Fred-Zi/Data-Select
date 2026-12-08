from catalog import *
import pyarrow.compute as pc
def main():
    with gzip.open(SF/'scores/global.jsonl.gz','rt') as f:
        keys={bytes.fromhex(r['record_key']) for r in map(json.loads,f) if r['pool']=='janus'}
    held={bytes.fromhex(r['record_key']):r for r in map(json.loads,(SF/'manifests/mixed/dev.jsonl').open()) if r['pool']=='janus'}
    with gzip.open(SF/'manifests/train_visual_index.jsonl.gz','rt') as f:
        witnesses={bytes.fromhex(r['record_key']):r['image_sha256'] for r in map(json.loads,f) if r['pool']=='janus'}
    for e in (e for e in read(SF/'manifests/shards.json') if e['pool']=='janus'):
        shard=e['shard_path'];stem=Path(shard).stem;dst=OUT/('janus_'+stem+'.sqlite')
        if dst.exists():continue
        pf=DATA/'JanusCode-800K'/shard;assert pf.stat().st_size==e['size']
        category=pq.read_table(pf,columns=['category'])['category'];assert len(category)==e['nrows']
        src=sqlite3.connect('file:'+str(DATA/'manifests/janus/files'/(stem+'.sqlite'))+'?mode=ro',uri=True)
        tmp=dst.with_suffix('.locator-part');tmp.unlink(missing_ok=True);db=sqlite3.connect(tmp)
        db.execute('pragma journal_mode=off');db.execute('pragma synchronous=off')
        db.execute('create table rows(pos integer primary key,key blob unique,task text,dev integer,meta blob,media blob)')
        db.execute('create table census(n integer,selected integer,witnesses integer)');cnt=acc=verified=0
        for pos,imgs in src.execute('select row_index,images_json from records order by row_index'):
            assert pos==cnt;cnt+=1
            key=hashlib.sha256(encode(repo['janus']+[shard,pos])).digest();dev=key in held
            if not dev and key not in keys:continue
            task=category[pos].as_py();(im,)=json.loads(imgs);h=im['sha256']
            meta=dict(key=key.hex(),pool='janus',task=task,shard=shard,row=pos,img_sha=h)
            if key in witnesses:assert witnesses[key]==h;verified+=1
            if dev:assert held[key]['image_sha256']==[h];meta['dev_msgs_sha']=sha(encode(held[key]['messages']))
            db.execute('insert into rows values(?,?,?,?,?,null)',(pos,key,'janus/'+task,int(dev),zlib.compress(encode(meta),1)));acc+=1
        assert cnt==len(category);db.execute('insert into census values(?,?,?)',(cnt,acc,verified));db.commit();db.close();src.close()
        tmp.replace(dst);print(stem,cnt,acc,verified,flush=True)
if __name__=='__main__':main()
