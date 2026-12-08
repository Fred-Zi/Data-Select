"""CPU integration check using real rows from the previously frozen routing fixtures."""
import os,tempfile,pathlib,json,sqlite3,zlib
import numpy as np
from catalog import *
from rank import run as rank
from joint_data import JointRows
from inputs import prepare
root=P.cwd();old=root.parent
with tempfile.TemporaryDirectory(dir='/dev/shm') as scratch:
    os.chdir(scratch)
    for folder in ('index','features','configs','progress','selected_ids','train_data'):P(folder).mkdir()
    c=dbopen();all_rows={};frozen=[]
    for si,pool in enumerate(['janus','vinci']):
        meta=list(map(json.loads,(old/'manifests'/f'{pool}_40.jsonl').open()))
        if pool=='janus':meta=[r for r in meta if r['images']]
        feat=P('features')/(pool+'.f32');frozen.append({'id':si,'path':'real_smoke_fixture_'+pool,'pool':pool})
        c.execute('insert into shards values(?,?,?,?,?)',(si,pool,len(meta),1,str(feat.resolve())))
        with feat.open('wb') as f:
            j=0
            for i,r in enumerate(meta):
                k=r['record_key'];all_rows[k]=r;fi=None
                if r['support']=='supported':
                    fi=j;j+=1;np.load(old/'cache/features-v1'/(k+'.npy')).astype('<f4').tofile(f)
                a,b=r['target_span']
                c.execute('insert into records(si,i,k,tag,images,seq,a,b,fi) values(?,?,?,?,?,?,?,?,?)',(si,i,k,r['support'],compact(r['images']),r['seq_len'],a,b,fi))
    c.commit();atomic('configs/shards.json',frozen);rank()
    selections=json.loads(P('progress/selection.json').read_text());paths={}
    for si,p in enumerate(['janus','vinci']):
        assert selections[p]['fallback']==0 and selections[p]['validation']['topK_identical']
        dest=P('train_data')/(p+'.sqlite');db=sqlite3.connect(dest);db.execute('create table samples(k text primary key,doc blob,pixels blob)')
        for k, in c.execute('select k from records where sel=1 and si=?',(si,)):
            r=all_rows[k].copy();images=[(old/'cache/img'/v).read_bytes() for v in r['images']]
            r.update(byte_lengths=list(map(len,images)),source=p);db.execute('insert into samples values(?,?,?)',(k,zlib.compress(compact(r).encode()),b''.join(images)))
        db.commit();db.close();paths[str(si)]=str(dest.resolve())
    atomic('configs/packed_paths.json',paths);dataset=JointRows()
    for k in dataset.chosen:
        r=dataset[k];x,q,vis,a,b,sizes=prepare(r,True);assert [a,b]==r['target_span'] and vis and len(x.input_ids[0])==r['seq_len']
    print(json.dumps({'sample_based_check':True,'selection':selections,'real_joint_rows_loaded':len(dataset.chosen)},indent=2))
    os.chdir(root)
