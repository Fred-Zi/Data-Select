"""CPU end-to-end checks against previously inspected real visibility examples."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
from PIL import Image

import vinci_midfocus_20261113 as run
from focus import layer_focus,project_area,target_area
from runtime import atomic_json


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run.guard()
    db=sqlite3.connect('file:'+str(run.SPLIT)+'?mode=ro',uri=True)
    audit=run.HOME/'res/selection_v2/visibility/full_pool_audit_200_v4'
    names=['013-vinci-python_chart','048-vinci-web','088-vinci-svg']
    cases=[]
    for name in names:
        directory=audit/name
        sample=run.read(directory/'sample.json')
        sid=db.execute('SELECT id FROM samples WHERE record_key=?',(sample['sample_id'],)).fetchone()[0]
        cases.append((sid,directory))
    started=time.time()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        outputs=list(pool.map(run.render_one,[sid for sid,_ in cases]))
    checks=[]
    for (sid,directory),(report,target) in zip(cases,outputs):
        assert report['state']=='supported',report
        raw,_,_=run.record(sid)
        from adapter import decode_image
        original_input=run.read(directory/'sample.json')['input']
        np.testing.assert_array_equal(np.asarray(decode_image(raw['image'])),np.asarray(Image.open(original_input).convert('RGB')))
        old=run.read(directory/'focus_status.json')
        old_target=project_area(target_area(np.asarray(Image.open(directory/'relevance.png'),dtype=float)/255),report['grid'])
        np.testing.assert_allclose(target,old_target,rtol=0,atol=1e-12)
        with np.load(directory/'attention.npz') as cached:
            attention=cached['attention']
        values=layer_focus(attention[17:21],np.ones_like(target),target)
        np.testing.assert_allclose(values,np.asarray(old['layers'])[17:21],rtol=0,atol=1e-10)
        assert np.isfinite(values).all()
        checks.append(dict(id=sid,example=directory.name,state='passed',
            alignment_error=report['alignment_error'],grid=report['grid'],
            layers=[17,18,19,20],layer_focus=values.tolist(),focus=float(values.mean()),
            exact_original_input_pixels=True,exact_existing_projected_target=True,
            existing_cached_attention=True,new_gpu_extraction_test=False))
        print('real_sample_passed',checks[-1],flush=True)
    result=dict(state='passed',checks=checks,elapsed_seconds=time.time()-started,
        protocol_sha256=run.sha(run.ROOT/'protocol.json'),
        unit_tests='See recovery_tests.json: timeout NULL support, infrastructure fatal, selection invariants and original SFT argv AST equality',
        no_new_gpu_used=True,no_human_iou_acceptance=True)
    atomic_json(run.ROOT/'cpu_preflight_validation.json',result)


if __name__=='__main__':
    main()
