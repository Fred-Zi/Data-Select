import gzip,hashlib,json,sqlite3
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];M=R/'manifests';B=128
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def select(root=R):
    R=Path(root);M=R/"manifests"
    plan=json.loads((M/'plan.json').read_bytes())
    order=np.load(M/'features.npy');db=sqlite3.connect(f'file:{M}/design.sqlite?mode=ro',uri=True)
    score=np.empty((len(order),5),dtype=np.float32);keys=[]
    for i in range((len(order)+B-1)//B):
        start=i*B
        with np.load(R/'results/features'/f'{i:06d}.npz') as data:
            ids=data['ids'];assert np.array_equal(ids,order[start:start+B])
            assert data['values'].shape==(len(ids),5)
            score[start:start+len(ids)]=data['values']
    assert np.isfinite(score).all()
    keys=np.array([x[0].hex() for x in db.execute("select key from samples where stage='train' order by id")],dtype='S64')
    db.close()
    assert len(keys)==len(order)==plan['N']
    pct=np.percentile(score,90,axis=0);votes=(score>=pct).sum(axis=1)
    k=plan['K'];idx=np.lexsort((keys,-votes))[:k];chosen=order[idx].copy()
    path=M/'selected_ids.tsv.gz'
    with gzip.open(path.with_suffix('.part'),'wt') as f:
        f.write('rank\tid\trecord_key\tvotes\n')
        for n,j in enumerate(idx):f.write(f'{n+1}\t{order[j]}\t{keys[j].decode()}\t{votes[j]}\n')
    path.with_suffix('.part').replace(path)
    np.savez(R/'results/scores.npz',ids=order,keys=keys,scores=score,votes=votes)
    np.random.default_rng(42).shuffle(chosen);np.save(M/'final.npy',chosen)
    save(M/'selection.json',dict(N=len(order),K=k,thresholds=pct.tolist(),votes_histogram=np.bincount(votes,minlength=6).tolist(),domains=['chart','web','svg','plot','chem'],ids_sha256=hashfile(path),order_sha256=hashfile(M/'final.npy')))
