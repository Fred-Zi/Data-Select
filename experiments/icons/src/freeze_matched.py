"""Freeze code references, independent dev and training eligibility before warmup."""
import gzip, hashlib, json, sqlite3, sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]; D=R.parent/'data'; M=R/'manifests'; V=D/'manifests/global_v2'
sys.path.insert(0,str(R.parent/'code/selection_v2'))
from audit import image_info,normalize_code
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
def ro(p):return sqlite3.connect('file:'+str(p)+'?mode=ro&immutable=1',uri=True)
def sha(s):return hashlib.sha256(s).hexdigest()
def encode(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    bench=R.parent/'self_filter_autodl/benchmark_20261127/inputs'
    bh={};bc=set(); counts={}
    for b in ['chart600','chart1800','svg','web','plot','chem']:
        rows=json.loads((bench/(b+'.json')).read_bytes());counts[b]=len(rows)
        for row in rows:
            h=row['image_sha']
            if h not in bh:
                blob=Path(row['image']).read_bytes();assert sha(blob)==h
                bh[h]=int(image_info(blob)['phash'],16)
            answer=Path(row['reference']).read_text() if b in ('chart600','chart1800','web') else row['reference']
            bc.add(sha(normalize_code(answer).encode()))
    assert sum(counts.values())==4112
    hashes=np.fromfile(V/'near_v1/hashes.u64',dtype='<u8')
    print('screening',len(hashes),'unique native images against',len(set(bh.values())),'benchmark perceptual hashes',flush=True)
    bad=np.zeros(len(hashes),dtype=bool)
    for lo in range(0,len(hashes),32768):
        block=hashes[lo:lo+32768];hit=bad[lo:lo+len(block)]
        for q in set(bh.values()):hit|=np.bitwise_count(block^np.uint64(q))<=8
    badph={format(int(x),'016x') for x in hashes[bad]}
    exact=ro(V/'exact_groups.sqlite');badgroups=set()
    for g,h,c,ph in exact.execute('select group_id,image_hash,code_hash,phash from samples where image_count=1'):
        if h in bh or c in bc or ph in badph:badgroups.add(g)
    split=ro(V/'frozen_20261030/split.sqlite')
    # Use the final repaired group IDs as the isolation unit, including all-input near components.
    exact.close()
    split.execute("attach database ? as ex",('file:'+str(V/'exact_groups.sqlite')+'?mode=ro&immutable=1',))
    group_hits=set()
    for final,g,img,code,ph in split.execute('select s.group_id,e.group_id,e.image_hash,e.code_hash,e.phash from samples s join ex.samples e on e.id=s.id where s.image_count=1'):
        if g in badgroups or img in bh or code in bc or ph in badph:group_hits.add(final)
    base=json.loads((M/'pool.json').read_bytes());spec={}
    for e in base['shards']:
        bits=np.zeros(e['nrows'],dtype=bool);bits[np.load(M/e['coordinates'])]=True
        spec[e['pool'],e['shard_path']]=bits
    # Map the source Arrow global row to its published parquet offset.
    partitions={e['file']:e['global_start'] for e in json.loads((D/'manifests/vinci/source_partitions.json').read_bytes())['partitions']}
    new=M/'design.building';new.unlink(missing_ok=True);out=sqlite3.connect(new)
    out.executescript('pragma journal_mode=off;pragma synchronous=off;create table samples(id integer primary key,key blob unique,file text,pos integer,task text,grp integer,stage text);')
    totals=Counter();vinci_pos=0;oldsource='';perfile=0
    for i,ds,src,pos,group,sp,eligible,part,task in split.execute('select id,dataset,source,row_index,group_id,split,training_eligible,source_partition,task from samples order by id'):
        orig=Path(src)
        if ds=='janus':
            shard='data/'+orig.name;offset=pos
        else:
            if oldsource!=src:
                assert pos==0
                oldsource=src;perfile=0
            assert pos==perfile;perfile+=1
            offset=vinci_pos-partitions[part];vinci_pos+=1;shard=part
        bits=spec[ds,shard];assert 0<=offset<len(bits)
        if not bits[offset]:continue
        totals['parent']+=1
        if not eligible or group in group_hits or sp not in ('train','dev'):continue
        key=hashlib.sha256(encode(base['sources'][ds]+[shard,offset])).digest()
        task=Path(shard).stem if ds=='vinci' else task
        out.execute('insert into samples values(?,?,?,?,?,?,?)',(i,key,ds+'_'+orig.stem+'.sqlite',pos,task,group,sp));totals[sp]+=1
    assert totals['parent']==base['N'] and vinci_pos==1507981
    out.executescript('create index stage_index on samples(stage);create index bygroup on samples(grp);')
    # Draw 32 independent group representatives per code family from the source-side dev split.
    tasks={'chart':('chart2code_1','chart2code_2','chart2code_refine','python_chart'), 'web':('web2html_1','web2html_2','web2html_refine','web_edit','web_generate'),
           'svg':('img2svg_1','img2svg_refine','svg'),'plot':('img2latex_1',),'chem':('plot2code_molecule',)}
    domains={t:k for k,vs in tasks.items() for t in vs}
    devrows=list(out.execute("select id,key,grp,task from samples where stage='dev'"))
    used=set(); anchors=[];evalrows=[]
    for dom in tasks:
        cand=sorted((sha(b'icons-reference-42'+key),i,key,g,t) for i,key,g,t in devrows if domains.get(t)==dom)
        part=[]
        for _,i,key,g,t in cand:
            if g in used:continue
            used.add(g);part.append(dict(id=i,record_key=key.hex(),group=g,domain=dom,task=t))
            if len(part)==32:break
        assert len(part)==32,(dom,len(part))
        anchors+=part
    for _,i,key,g,t in sorted((sha(b'icons-independent-dev-42'+key),i,key,g,t) for i,key,g,t in devrows):
        if g in used:continue
        used.add(g);evalrows.append(dict(id=i,record_key=key.hex(),group=g,task=t))
        if len(evalrows)==64:break
    assert len(evalrows)==64
    out.executemany("update samples set stage='reference' where id=?",[(r['id'],) for r in anchors])
    out.executemany("update samples set stage='eval' where id=?",[(r['id'],) for r in evalrows])
    out.execute("delete from samples where stage='dev'")
    assert not out.execute('select grp from samples group by grp having count(distinct stage)>1 limit 1').fetchone()
    out.commit();out.close();new.replace(M/'design.sqlite')
    db=ro(M/'design.sqlite')
    order=np.fromiter((x[0] for x in db.execute("select id from samples where stage='train' order by id")),np.int64)
    rng=np.random.default_rng(42)
    for stage,ids in [('warm',rng.choice(order,len(order)//20,replace=False)),('features',order),('reference',[r['id'] for r in anchors]),('dev',[r['id'] for r in evalrows])]:
        np.save(M/(stage+'.npy'),np.asarray(ids,dtype=np.int64))
    for name,rows in [('references',anchors),('independent_dev',evalrows)]:
        (M/(name+'.json')).write_text(json.dumps(rows,indent=2))
    cfg=dict(N=len(order),K=(len(order)+5)//10,prior_N=base['N'],before_reference=dict(totals),warm=len(order)//20,reference=len(anchors),dev=len(evalrows),benchmark_counts=counts,benchmark_image_sha_count=len(bh),forbidden_groups=len(group_hits),reference_per_task=32,group_hash=hashfile(V/'frozen_20261030/split.sqlite'),orders={st:hashfile(M/(st+'.npy')) for st in ['warm','reference','features','dev']})
    (M/'plan.json').write_text(json.dumps(cfg,indent=2));print(cfg,flush=True)
if __name__=='__main__':main()
