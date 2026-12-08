import gzip,json
from catalog import *
def export():
    c=sqlite3.connect('file:index/catalog.sqlite?mode=ro',uri=True)
    sources=plan();P('scores').mkdir(exist_ok=True)
    selection=json.loads(P('progress/selection.json').read_text());files={}
    for pool in selection:
        dest=P('scores')/(pool+'.jsonl.gz');tmp=dest.with_suffix('.part');n=0;eligible=0
        with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=3) as w:
            for si,i,k,reason,seq,code,images,score,sel in c.execute('select s.si,r.i,r.k,r.tag,r.seq,r.code,r.images,r.score,r.sel from shards s join records r on s.si=r.si where pool=? order by s.si,i',(pool,)):
                d=dict(record_key=k,shard=sources[si]['path'],row_index=i,status=reason,seq_len=seq,answer_sha256=code or None,image_sha256=json.loads(images),score=score,selected=bool(sel))
                w.write(compact(d)+'\n');n+=1;eligible+=not reason.startswith('excluded:')
        assert eligible==selection[pool]['N'];tmp.replace(dest)
        files[pool]={'rows':n,'file':str(dest),'sha256':checksum(dest)}
    atomic('progress/score_export.json',files)
if __name__=='__main__':export()
