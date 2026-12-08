"""Versioned recovery; preserve original protocol, failures and successful scores."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import shutil
import time

import numpy as np

import vinci_midfocus_20261107 as old
import vinci_midfocus_20261110 as new
from runtime import atomic_json


def prepare():
    old.guard()
    new.prepare()
    p=new.guard()
    previous=old.guard()
    assert p['records_per_arm']==previous['records_per_arm']==132884
    assert p['task_quotas']==previous['task_quotas']
    assert p['layers']==previous['layers']==[17,18,19,20]
    assert p['training_protocol_sha256']==previous['training_protocol_sha256']
    assert p['chunks_sha256']==previous['chunks_sha256']
    assert p['pool_ids_sha256']==previous['pool_ids_sha256']
    marker=new.ROOT/'migration.json'
    if marker.exists():
        assert new.read(marker)['state']=='completed'
        return
    migrated=[]
    total_rows=total_scores=0
    for meta_path in sorted((old.ROOT/'chunks').glob('*.json')):
        name=meta_path.stem
        source=old.read(meta_path)
        assert source['protocol_sha256']==old.sha(old.ROOT/'protocol.json')
        masks=old.chunk_paths(name)[1]
        assert old.sha(masks)==source['masks_sha256']
        new_meta,new_masks,new_scores=new.chunk_paths(name)
        if not new_masks.exists():shutil.copyfile(masks,new_masks)
        assert new.sha(new_masks)==old.sha(masks)
        revised=deepcopy(source)
        revised['protocol_sha256']=new.sha(new.ROOT/'protocol.json')
        revised['reused_from']=dict(path=str(meta_path),sha256=old.sha(meta_path),
            policy='Already completed stability-verified rows; render/score algorithms unchanged')
        atomic_json(new_meta,revised)
        score_path=old.chunk_paths(name)[2]
        count=0
        if score_path.exists():
            scored=old.read(score_path)
            assert scored['state']=='completed'
            assert scored['metadata_sha256']==old.sha(meta_path)
            assert scored['protocol_sha256']==old.sha(old.ROOT/'protocol.json')
            assert {r['id'] for r in scored['rows']}=={r['id'] for r in source['rows'] if r['state']=='supported'}
            for row in scored['rows']:
                assert np.isfinite(row['focus']) and len(row['layer_focus'])==4
                assert np.isclose(row['focus'],np.mean(row['layer_focus']),rtol=0,atol=1e-12)
            before=deepcopy(scored['rows'])
            scored['metadata_sha256']=new.sha(new_meta)
            scored['protocol_sha256']=new.sha(new.ROOT/'protocol.json')
            scored['reused_from']=dict(path=str(score_path),sha256=old.sha(score_path))
            atomic_json(new_scores,scored)
            assert new.read(new_scores)['rows']==before
            count=len(before)
        migrated.append(dict(name=name,rows=len(source['rows']),scores=count,
            original_metadata_sha256=old.sha(meta_path),original_masks_sha256=old.sha(masks),
            copied_metadata_sha256=new.sha(new_meta)))
        total_rows+=len(source['rows']);total_scores+=count
    atomic_json(marker,dict(state='completed',completed_at=datetime.now().astimezone().isoformat(),
        old_protocol_sha256=old.sha(old.ROOT/'protocol.json'),new_protocol_sha256=new.sha(new.ROOT/'protocol.json'),
        rows=total_rows,scores=total_scores,chunks=migrated,
        unchanged='All existing masks and per-row scores; full pool, layers, quotas and SFT argv'))
    print('Preserved and reused',total_rows,'completed CPU rows and',total_scores,'GPU scores',flush=True)


def launch():
    p=new.guard()
    validation=new.read(new.ROOT/'cpu_preflight_validation.json')
    assert validation['state']=='passed'
    assert validation['protocol_sha256']==new.sha(new.ROOT/'protocol.json')
    migration=new.read(new.ROOT/'migration.json')
    assert migration['state']=='completed'
    assert new.read(new.ROOT/'recovery_tests.json')['state']=='passed'
    superseded=[]
    for name in ['830_midfocus_select','840_midfocus_validate_training',
                 '850_train_vinci_focus_bottom_mid17_20','850_train_vinci_focus_top_mid17_20']:
        path=new.RUNS/'status'/(name+'.json')
        if path.exists():
            assert new.read(path)['state']=='superseded'
            continue
        queue=new.RUNS/'queue'/(name+'.json')
        assert queue.exists()
        atomic_json(path,dict(id=name,state='superseded',kind=new.read(queue)['kind'],
            no_process_started=True,finished_at=time.time(),
            reason='Replaced by independent20261110 r2 pipeline; original failed CPU jobs and successful GPU jobs preserved',
            replacement_root=str(new.ROOT),original_queue_sha256=new.sha(queue)))
        superseded.append(name)
    new.launch()
    atomic_json(new.ROOT/'recovery_launch.json',dict(state='submitted',
        launched_at=datetime.now().astimezone().isoformat(),superseded_pending_jobs=superseded,
        migration_sha256=new.sha(new.ROOT/'migration.json'),
        validation_sha256=new.sha(new.ROOT/'cpu_preflight_validation.json'),
        tests_sha256=new.sha(new.ROOT/'recovery_tests.json'),
        recovery_script_sha256=new.sha(__file__),training_has_not_started_yet=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','launch'])
    args=parser.parse_args()
    globals()[args.mode]()
