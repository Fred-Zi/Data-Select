import json,os,sqlite3,shutil,zlib,struct
from catalog import *
def destdir():
    extra=P('/root/scalselect-full-training');extra.mkdir(exist_ok=True)
    return max([P('train_data').resolve(),extra],key=lambda p:shutil.disk_usage(p).free)
def pack():
    from export_scores import export
    if not P('progress/score_export.json').is_file():export()
    c=dbopen();selection=json.loads(P('progress/selection.json').read_text())
    for pool,d in selection.items():
        assert checksum(P('selected_ids')/(pool+'.jsonl'))==d['selected_sha256']
        assert c.execute('select count(*) from records r join shards s on s.si=r.si where s.pool=? and sel=1',(pool,)).fetchone()[0]==d['K']
    paths=P('configs/packed_paths.json');packed=json.loads(paths.read_text()) if paths.exists() else {}
    for s in plan():
        si=s['id'];key=str(si);feature=P(c.execute('select feature_path from shards where si=?',(si,)).fetchone()[0])
        receipt=P('progress')/f'ranked_shard_{si}.json'
        if not receipt.exists():
            assert feature.is_file()
            atomic(receipt,dict(feature_sha256=checksum(feature),feature_bytes=feature.stat().st_size,shard=s['path']))
        # Per-row scores and exact selected IDs are durable; recycle only this run's reproducible scratch vectors.
        if feature.is_file():feature.unlink()
        if key in packed:continue
        chosen={i:(k,code,imgs,a,b,L) for i,k,code,imgs,a,b,L in c.execute('select i,k,code,images,a,b,seq from records where si=? and sel=1',(si,))}
        if not chosen:
            packed[key]=None;atomic(paths,packed);continue
        work=P('progress')/f'pack_target_{si}.json'
        if not work.exists():atomic(work,{'path':str(destdir()/f'{si}.sqlite')})
        pp=json.loads(work.read_text())['path'];dst=sqlite3.connect(pp)
        dst.execute('create table if not exists samples(k text primary key, doc blob, pixels blob)')
        src=local_shard(s);seen=0
        for i,raw in stream(src):
            if i not in chosen:continue
            k,code,imgs,a,b,L=chosen[i];r=unpack(s,i,raw)
            assert k==r['record_key'] and json.loads(imgs)==r['images'] and digest(r['messages'][-1]['content'])==code
            rawimgs=r.pop('_image_bytes');r.update(target_span=[a,b],seq_len=L,source=s['pool'])
            sizes=[len(i) for i in rawimgs];r['byte_lengths']=sizes
            dst.execute('insert or ignore into samples values(?,?,?)',(k,zlib.compress(compact(r).encode(),2),b''.join(rawimgs)))
            seen+=1
            if seen%128==0:dst.commit()
        dst.commit();assert seen==len(chosen)==dst.execute('select count(*) from samples').fetchone()[0]
        dst.close();release(src);packed[key]=pp;atomic(paths,packed)
    atomic('progress/packed.json',{'selected':sum(x['K'] for x in selection.values()),'shards':len(packed)})
if __name__=='__main__':pack()
