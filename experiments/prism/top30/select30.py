"""Extend the verified Top10 rankings, freezing both cohorts and their historical dev sets."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
reference=Path(sys.argv[1])
frozen=reference/'manifests/public_seed42_fullscale_v3/freeze_v1'
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
index=np.load(frozen/'sample_index.npy',mmap_mode='r')
summary={}
for code,(source,prior) in enumerate([('JanusCode','prism_visual_top10'),('VinciCoder','prism_top10')]):
    old=json.loads((reference/f'selected_ids/fullscale/{prior}/{source}.json').read_text())
    scorepath=reference/old['score_file']
    assert digest(scorepath)==old['score_sha256'] and digest(frozen/'sample_index.npy')==old['frozen_index_sha256']
    scored=np.load(scorepath,mmap_mode='r')
    mask=index['eligible'] & (index['source']==code)
    ids=np.flatnonzero(mask & (index['split']==0))
    assert np.array_equal(ids,scored['index']) and np.array_equal(index['key'][ids],scored['key'])
    visual=index['image_count'][ids]>0 if code==0 else np.ones(len(ids),dtype=bool)
    pos=np.flatnonzero(visual & scored['score_available'] & np.isfinite(scored['score']))
    n=int(visual.sum())
    k=(3*n+5)//10
    assert len(pos)>=k
    top=pos[np.lexsort((scored['key'][pos].view('S32'), scored['score'][pos]))[:k]]
    train=ids[top]
    keys=[bytes(x).hex() for x in index['key'][train]]
    assert keys[:old['K']]==old['selected_ids']
    devkeys=set(json.loads((frozen/(source+'_dev.json')).read_text())['ids'])
    dev=np.array([i for i in np.flatnonzero(mask & (index['split']==1)) if bytes(index['key'][i]).hex() in devkeys])
    assert len(dev)==len(devkeys)==512 and not np.intersect1d(index['component'][train],index['component'][dev]).size
    out=root/'selection'
    (out/(source+'.ids')).write_text('\n'.join(keys)+'\n')
    for suffix,values in [('train',train),('dev',dev)]:
        np.save(out/f'{source}.{suffix}.npy',values)
    summary[source]=dict(n=n,k=k,dev=len(dev),steps=(k+15)//16,old_prefix=old['K'],ids_sha256=digest(out/(source+'.ids')),score_sha256=old['score_sha256'],index_sha256=old['frozen_index_sha256'],
                         train_sha256=digest(out/f'{source}.train.npy'),dev_sha256=digest(out/f'{source}.dev.npy'))
print(json.dumps(summary,indent=2))
(out/'lock.json').write_text(json.dumps(summary,indent=2)+'\n')
