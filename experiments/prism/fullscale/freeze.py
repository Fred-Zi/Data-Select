"""CPU global component split for the completed public full-source ingestion.

Union all raw records before applying eligibility; persist sample index and
union checkpoints. New split, independent of inaccessible historical IDs.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
import collections,fcntl,hashlib,heapq,json,pathlib,pickle,shutil,sqlite3,time,zlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/fullscale/run.json').read_text())
MAN=ROOT/CFG['persistent_data_root'];OUT=MAN/'freeze_v1'
DT=np.dtype([('key','V32'),('source','u1'),('shard','u1'),('row','<u4'),('eligible','?'),
             ('image_count','<u2'),('task','<u2'),('tokens','<u4'),('supervised','<u4'),
             ('component','<i4'),('split','u1')])

def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
    return h.hexdigest()

def guard(extra=0):
    assert shutil.disk_usage(ROOT).free>CFG['persistent_reserve_bytes']+64*2**20+extra,'5 GiB reserve guard'

def dump(path,obj):
    guard();t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2));t.replace(path)

def tags(r):
    return [b'c'+bytes.fromhex(r['code_hash']),b't'+bytes.fromhex(r['template_group']),
            b'd'+bytes.fromhex(r['duplicate_group'])]+[b'i'+bytes.fromhex(h) for h in r['image_hashes'] if h]

def union(parent,index,a,b):
    a=find(parent,a);b=find(parent,b)
    if a!=b:
        if bytes(index['key'][a])<bytes(index['key'][b]):parent[b]=a
        else:parent[a]=b

def find(parent,i):
    while int(parent[i])!=i:
        parent[i]=parent[int(parent[i])];i=int(parent[i])
    return i

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lease=(OUT/'freeze.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'frozen.json').exists():print('ALREADY_FROZEN');return
    sources=['JanusCode','VinciCoder'];inputs=[]
    for p in MAN.glob('*.sqlite'):
        db=sqlite3.connect(f'file:{p}?mode=ro',uri=True)
        spec=json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
        count,lo,hi=db.execute('SELECT count(*),min(source_row),max(source_row) FROM records').fetchone();db.close()
        state=ROOT/'logs/fullscale/ingestion'/(p.stem+'.json')
        assert state.exists() and json.loads(state.read_text()).get('complete'),str(p)
        assert lo==0 and hi+1==count
        inputs.append({'path':str(p.relative_to(ROOT)),**spec,'N':count,'sha256':sha_file(p)})
    inputs.sort(key=lambda x:(x['source'],x['shard']))
    assert len(inputs)==37 and sum(x['N'] for x in inputs)==2311082
    identity={'inputs':inputs,'code_sha256':sha_file(pathlib.Path(__file__)),
              'config_sha256':sha_file(ROOT/'configs/fullscale/run.json'),
              'quarantine_sha256':sha_file(ROOT/'configs/v2/probe_quarantine.json')}
    if (OUT/'input_lock.json').exists():assert json.loads((OUT/'input_lock.json').read_text())==identity
    else:dump(OUT/'input_lock.json',identity)
    N=sum(x['N'] for x in inputs);guard(N*DT.itemsize)
    idxpath=OUT/'sample_index.npy';new=not idxpath.exists()
    index=np.lib.format.open_memmap(idxpath,mode='w+' if new else 'r+',dtype=DT,shape=(N,))
    checkpoint=OUT/'union.pkl';state={'n':0,'parent':np.arange(N,dtype=np.int32),'lookup':{},'tasks':{},'probes':[]}
    if checkpoint.exists():
        with checkpoint.open('rb') as f:state=pickle.load(f)
    parent=state['parent'];lookup=state['lookup'];taskmap=state['tasks'];probes=set(json.loads((ROOT/'configs/v2/probe_quarantine.json').read_text())['probe_record_keys'])
    start=time.monotonic();cursor=0
    def save():
        index.flush();guard(max(128*2**20,checkpoint.stat().st_size if checkpoint.exists() else 0))
        temp=checkpoint.with_suffix('.tmp')
        with temp.open('wb') as f:pickle.dump(state,f,protocol=5)
        temp.replace(checkpoint)
        progress={'stage':'GLOBAL_TRANSITIVE_GROUP_UNION','processed':state['n'],'total':N,
                  'seconds_this_invocation':time.monotonic()-start,'CUDA_VISIBLE_DEVICES':''}
        dump(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
    if not state.get('union_complete'):
        for shard,inp in enumerate(inputs):
            offset=cursor;cursor+=inp['N']
            if cursor<=state['n']:continue
            db=sqlite3.connect(f"file:{ROOT/inp['path']}?mode=ro",uri=True)
            for row,k,payload,eligible in db.execute('SELECT source_row,record_key,payload,eligible FROM records WHERE source_row>=? ORDER BY source_row',(max(0,state['n']-offset),)):
                r=json.loads(zlib.decompress(payload));i=offset+row;assert i==state['n'] and k.hex()==r['record_key']
                meta=r['eligibility'].get('meta',{});task=(r['source'],r['task'])
                if task not in taskmap:taskmap[task]=len(taskmap)
                index[i]=(k,sources.index(r['source']),shard,row,bool(eligible),r['image_count'],taskmap[task],meta.get('tokens',0),meta.get('supervised_tokens',0),i,255)
                if k.hex() in probes:state['probes'].append(i)
                for tag in tags(r):
                    if tag in lookup:union(parent,index,i,lookup[tag])
                    else:lookup[tag]=i
                state['n']=i+1
                if state['n']%50000==0:save()
            db.close()
        state['union_complete']=True;state['lookup']={};lookup.clear();save()
    quarantine={find(parent,i) for i in state['probes']}
    root_splits={}
    for i in range(N):
        root=find(parent,i);index['component'][i]=root
        if root not in root_splits:
            h=hashlib.sha256(('42:split:'+bytes(index['key'][root]).hex()).encode()).hexdigest()
            root_splits[root]=2 if root in quarantine else int(int(h[:12],16)/16**12<CFG['split']['dev_fraction'])
        index['split'][i]=root_splits[root]
    index.flush()
    # Independent second pass checks every original group against the split.
    masks={};seen=0
    for shard,inp in enumerate(inputs):
        db=sqlite3.connect(f"file:{ROOT/inp['path']}?mode=ro",uri=True)
        for row,k,payload in db.execute('SELECT source_row,record_key,payload FROM records ORDER BY source_row'):
            r=json.loads(zlib.decompress(payload));assert bytes(index['key'][seen])==k
            bit=1<<int(index['split'][seen])
            for tag in tags(r):
                mask=masks.get(tag,0)|bit;assert mask in [1,2,4], 'group leaks across splits';masks[tag]=mask
            seen+=1
            if seen%100000==0:
                progress={'stage':'INDEPENDENT_GROUP_OVERLAP_AUDIT','processed':seen,'total':N}
                dump(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
        db.close()
    assert seen==N
    report={'name':'public_seed42_fullscale_v3_freeze_v1','raw_rows':N,'sources':{},'source_lock_sha256':sha_file(ROOT/'source_lock.json'),
            'group_overlap':{'code':0,'image':0,'template':0,'duplicate':0},'group_audit_raw_rows':seen,
            'split_rule':'global transitive components; min record_key; sha256(42:split:component); dev probability .1',
            'quarantine_rule':'entire component of prior isolated compatibility probe; split=2',
            'quarantined_raw_rows':int((index['split']==2).sum()),'split_encoding':{'0':'train','1':'dev','2':'contract_probe'},
            'K_rule':'per source K=floor(0.1*N+0.5), exact integer half-up; task/modality/support largest remainder still pending feature support freeze',
            'index_dtype':str(DT),'tasks':{str(v):list(k) for k,v in taskmap.items()},
            'ranking_started':False,'training_started':False,'sample_index_sha256':sha_file(idxpath)}
    for source in sources:
        base=(index['source']==sources.index(source))&index['eligible']
        train=np.flatnonzero(base&(index['split']==0));dev=np.flatnonzero(base&(index['split']==1))
        picked=heapq.nsmallest(CFG['split']['dev_diagnostic_cap_per_source'],dev,
            key=lambda i:hashlib.sha256(b'42:dev:'+bytes(index['key'][i])).digest())
        dump(OUT/f'{source}_dev.json',{'ids':[bytes(index['key'][i]).hex() for i in picked],'N':len(picked),'eligible_dev_all':len(dev)})
        report['sources'][source]={'eligible_train_N':len(train),'selected_budget_K':(len(train)+5)//10,
                                   'eligible_dev_all':len(dev),'dev_diagnostic':len(picked)}
    dump(OUT/'frozen.json',report);dump(OUT/'progress.json',{'stage':'COMPLETE','raw_rows':N,'ranking_started':False,'training_started':False})
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
