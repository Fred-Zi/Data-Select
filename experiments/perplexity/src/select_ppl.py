"""Global fixed budget on the training side of the original split."""
from collections import Counter
import gzip,sqlite3
from ppl_data import root,read,write,sha_file,jbytes,sha,shards
def main():
    assert read('scores/complete.json')=={'train':1977834,'dev':64}
    db=sqlite3.connect('file:scores/ppl.sqlite?mode=ro',uri=True)
    out=sqlite3.connect('selected_ids/coordinates.sqlite')
    out.execute('create table if not exists selected(sel integer primary key,shard integer,row_num integer,key text unique,nll real,ppl real)')
    n=db.execute('select count(*) from scores where subset=1').fetchone()[0];k=n//10
    order=db.execute('select shard,rowidx,key,nll,ppl from scores where subset=1 order by nll desc,key asc limit ?',(k,))
    summary=Counter();p=root/'selected_ids/ordered.jsonl.gz';tmp=p.with_suffix('.tmp')
    with out,tmp.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as f:
        out.execute('delete from selected')
        for rank,(s,i,key,nll,ppl) in enumerate(order,1):
            out.execute('insert into selected values(?,?,?,?,?,?)',(rank,s,i,key,nll,ppl))
            pool=shards[s]['pool'];summary[pool]+=1
            f.write(jbytes(dict(rank=rank,record_key=key,pool=pool,shard=shards[s]['shard_path'],source_row=i,nll=nll,ppl=ppl))+b'\n')
    assert rank==k and sum(summary.values())==197783
    tmp.replace(p)
    write('selected_ids/done.json',dict(identity=sha_file(p),N=n,K=k,selected_by_source=dict(summary),cutoff_nll=nll,cutoff_ppl=ppl,tie='record_key ascending',score='mean answer NLL descending'))
if __name__=='__main__':main()
