"""Reproduce the frozen 10% ordering and expand its prefix to 20%."""
import hashlib
import json
from pathlib import Path
import numpy as np
import prism_data as data

OUT=data.ROOT/'selected_ids/fullscale/prism_top20'
PRIOR={'VinciCoder':('prism_top10','68db1d405d902fba5336276824be75fc70de5d79e38e2c843de15ab847989ed5'),
       'JanusCode':('prism_visual_top10','ff303757f91bfc491e012d1eabf0cbc3877210fb57c98fe492d0d2653ccabae3')}

def catalog(source):
    data.verify_frozen()
    group,old_hash=PRIOR[source]
    old=data.ROOT/'selected_ids/fullscale'/group/(source+'.json')
    assert data.sha_file(old)==old_hash
    prior=json.loads(old.read_text())
    table=data.ROOT/prior['score_file']
    assert data.sha_file(table)==prior['score_sha256']
    scores=np.load(table,mmap_mode='r')
    idx=data.INDEX
    eligible=(idx['source']==data.SOURCES.index(source)) & idx['eligible']
    train=np.flatnonzero(eligible & (idx['split']==0))
    assert np.array_equal(train,scores['index']) and np.array_equal(idx['key'][train],scores['key'])
    visual=idx['image_count'][train]>0
    pool=visual if source=='JanusCode' else np.ones(len(train),dtype=bool)
    assert np.all(scores['score_available'][pool]) and np.isfinite(scores['score'][pool]).all()
    pos=np.flatnonzero(pool)
    rank=pos[np.lexsort((scores['key'][pos].view('S32'), scores['score'][pos]))]
    n=len(pos); k=(2*n+5)//10
    selected=train[rank[:k]]
    keys=[data.key(i) for i in selected]
    assert keys[:prior['K']]==prior['selected_ids'] and len(set(keys))==k
    dev_manifest=data.FROZEN/(source+'_dev.json')
    dev_keys=set(json.loads(dev_manifest.read_text())['ids'])
    dev=np.array([i for i in np.flatnonzero(eligible & (idx['split']==1)) if data.key(i) in dev_keys],dtype=np.int64)
    assert len(dev)==len(dev_keys)==512 and not np.intersect1d(idx['component'][selected],idx['component'][dev]).size
    manifest=OUT/(source+'.json')
    record=dict(source=source,K=k,N=n,selected_ids=keys,dev_sha256=data.sha_file(dev_manifest),
                old_manifest_sha256=old_hash,ten_percent_prefix_verified=prior['K'],ranking_sha256=prior['score_sha256'],
                frozen_index_sha256=data.REPORT['sample_index_sha256'],tie_break='record_key ascending',direction='ascending',
                eligibility='eligible visual train' if source=='JanusCode' else 'eligible train',budget='20% half-up')
    if manifest.exists():
        assert json.loads(manifest.read_text())==record
    else:
        data.dump(manifest,record)
    return selected,dev,data.sha_file(manifest)

if __name__=='__main__':
    for source in PRIOR:
        selected,dev,digest=catalog(source)
        np.save(OUT/(source+'_rows.npy'),np.sort(np.r_[selected,dev]))
        print(source,len(selected),len(dev),digest,flush=True)
