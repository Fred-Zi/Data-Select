"""Stage and train the immutable Janus visual-only PRISM cohort."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import prism_data as data
import prism_sft_data as samples

SOURCE = 'JanusCode'
VARIANT = 'PRISM-v5-VisualTrainTop10'
MANIFEST = data.ROOT / 'selected_ids/fullscale/prism_visual_top10/JanusCode.json'
EXPECTED = 'ff303757f91bfc491e012d1eabf0cbc3877210fb57c98fe492d0d2653ccabae3'
OUT = data.ROOT / 'artifacts/fullscale/prism/sft-visual-top10/JanusCode'
CACHE = Path('/root/prism-recovery-storage/janus-visual-top10')
LOG = data.LOG / 'janus_visual_top10'

def catalog(source, pilot=False):
    assert source == SOURCE and not pilot
    data.verify_frozen()
    assert data.sha_file(MANIFEST) == EXPECTED
    selected = json.loads(MANIFEST.read_text())
    assert selected['variant'] == VARIANT and selected['source'] == SOURCE
    assert selected['frozen_index_sha256'] == data.REPORT['sample_index_sha256']
    index = data.INDEX
    eligible = index['eligible'] & (index['source'] == data.SOURCES.index(source))
    ids = np.flatnonzero(eligible & (index['split'] == 0))
    file = data.ROOT / selected['score_file']
    assert data.sha_file(file) == selected['score_sha256']
    scores = np.load(file, mmap_mode='r')
    assert np.array_equal(scores['index'], ids) and np.array_equal(scores['key'],index['key'][ids])
    visual = index['image_count'][ids] > 0
    assert np.array_equal(visual, scores['score_available'] & np.isfinite(scores['score']))
    pos = np.flatnonzero(visual)
    k = (len(pos) + 5) // 10
    assert len(pos) == selected['visual_train_N'] == 260924 and k == selected['K'] == 26092
    order = np.lexsort((scores['key'][pos].view('S32'), scores['score'][pos]))
    train = ids[pos[order[:k]]].astype(np.int64)
    assert [data.key(i) for i in train] == selected['selected_ids']
    dev_keys = set(json.loads((data.FROZEN / 'JanusCode_dev.json').read_text())['ids'])
    dev = np.array([i for i in np.flatnonzero(eligible & (index['split'] == 1)) if data.key(i) in dev_keys],dtype=np.int64)
    assert len(dev_keys) == len(dev) == 512 and not np.intersect1d(index['component'][train], index['component'][dev]).size
    return train, dev, EXPECTED

def cache_for(source, pilot=False):
    assert source == SOURCE and not pilot
    return CACHE

def train_root(source, pilot=False):
    assert source == SOURCE and not pilot
    return OUT

def main():
    action = argparse.ArgumentParser()
    action.add_argument('action', choices=['check','stage','train'])
    mode = action.parse_args().action
    data.CFG.update(persistent_reserve_bytes=3*2**30, scratch_reserve_bytes=3*2**30)
    samples.catalog = catalog
    samples.cache_for = cache_for
    import prism_sft as trainer
    trainer.PRISM_VARIANT = VARIANT
    trainer.train_root = train_root
    train, dev, signature = trainer.catalog(SOURCE)
    audit = dict(variant=VARIANT, selection=str(MANIFEST), selection_sha256=signature,
                 train=len(train), unique_train=len(np.unique(train)), no_image=int(np.count_nonzero(data.INDEX['image_count'][train]==0)),
                 dev=len(dev), train_ids_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                 dev_ids_sha256=hashlib.sha256(dev.tobytes()).hexdigest(), output=str(trainer.train_root(SOURCE)),
                 stage_ready=str(trainer.ready_path(SOURCE)), entry_sha256=data.sha_file(Path(__file__)))
    assert audit['unique_train']==26092 and audit['no_image']==0 and trainer.cache_for(SOURCE)==CACHE
    contract=LOG/'input.json'
    if contract.exists(): assert json.loads(contract.read_text())==audit
    else: data.dump(contract,audit)
    print('VERIFIED_TRAIN_INPUT',json.dumps(audit),flush=True)
    if mode=='stage':
        import prism_vinci_mirror as mirror
        spec=data.LOCK[SOURCE]
        prefix=f"/datasets/{spec['repo']}/resolve/{spec['revision']}/"
        mirror.OBJECTS.update({prefix+o['path']:o['size'] for o in spec['parquet_object_lock']['parquet_objects']})
        data.SCRATCH.mkdir(parents=True,exist_ok=True)
        data.chunked_open=mirror.open_pinned
        try: samples.stage(SOURCE)
        except mirror.RangeUnavailable as e:
            print('RETRY_PUBLIC_SOURCE',str(e),flush=True)
            sys.exit(75)
    elif mode=='train':
        sys.argv=[str(Path(trainer.__file__)), SOURCE]
        trainer.main()

if __name__=='__main__':
    main()
