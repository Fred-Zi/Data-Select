"""Versioned bounded-render recovery; retain original scores and partial journals."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import shutil
import sqlite3
import time
import numpy as np
import vinci_midfocus_20261110 as old
import vinci_midfocus_20261113 as new
from runtime import atomic_json


def prepare():
    previous=old.guard()
    new.prepare()
    current=new.guard()
    for key in ['records_per_arm','pool_records','task_quotas','layers','score','attention','query',
                'focus_area','target','visibility','support_policy','support_rank_ties',
                'training_protocol_sha256','chunks_sha256','pool_ids_sha256']:
        assert current[key]==previous[key],key
    marker=new.ROOT/'migration.json'
    if marker.exists():
        assert new.read(marker)['state']=='completed'
        return
    migrated=[];total_rows=total_scores=0
    for meta_path in sorted((old.ROOT/'chunks').glob('*.json')):
        name=meta_path.stem;source=old.read(meta_path)
        assert source['protocol_sha256']==old.sha(old.ROOT/'protocol.json')
        masks=old.chunk_paths(name)[1]
        assert old.sha(masks)==source['masks_sha256']
        new_meta,new_masks,new_scores=new.chunk_paths(name)
        if not new_masks.exists():shutil.copyfile(masks,new_masks)
        assert new.sha(new_masks)==old.sha(masks)
        revised=deepcopy(source);revised['protocol_sha256']=new.sha(new.ROOT/'protocol.json')
        revised['reused_from']=dict(path=str(meta_path),sha256=old.sha(meta_path),
            policy='Completed rows preserve the same render budget, raster contract, target and Focus formula')
        atomic_json(new_meta,revised)
        score_path=old.chunk_paths(name)[2];count=0
        if score_path.exists():
            scored=old.read(score_path)
            assert scored['state']=='completed' and scored['metadata_sha256']==old.sha(meta_path)
            assert scored['protocol_sha256']==old.sha(old.ROOT/'protocol.json')
            assert {r['id'] for r in scored['rows']}=={r['id'] for r in source['rows'] if r['state']=='supported'}
            for row in scored['rows']:
                assert np.isfinite(row['focus']) and len(row['layer_focus'])==4
                assert np.isclose(row['focus'],np.mean(row['layer_focus']),rtol=0,atol=1e-12)
            before=deepcopy(scored['rows'])
            scored.update(metadata_sha256=new.sha(new_meta),protocol_sha256=new.sha(new.ROOT/'protocol.json'),
                          reused_from=dict(path=str(score_path),sha256=old.sha(score_path)))
            atomic_json(new_scores,scored)
            assert new.read(new_scores)['rows']==before
            count=len(before)
        migrated.append(dict(name=name,rows=len(source['rows']),scores=count,
            original_metadata_sha256=old.sha(meta_path),original_masks_sha256=old.sha(masks)))
        total_rows+=len(source['rows']);total_scores+=count
    journals=[]
    for producer in range(new.PRODUCERS):
        source=old.ROOT/'journal'/f'producer{producer}.sqlite'
        dest=new.ROOT/'journal'/source.name
        assert not dest.exists(), 'Migration must not overwrite an active journal'
        with sqlite3.connect('file:'+str(source)+'?mode=ro',uri=True) as src, sqlite3.connect(dest) as dst:
            src.backup(dst)
            count=dst.execute('SELECT COUNT(*) FROM completed').fetchone()[0]
            assert count==src.execute('SELECT COUNT(*) FROM completed').fetchone()[0]
            journals.append(dict(producer=producer,rows=count,source=str(source)))
    atomic_json(marker,dict(state='completed',completed_at=datetime.now().astimezone().isoformat(),
        old_protocol_sha256=old.sha(old.ROOT/'protocol.json'),new_protocol_sha256=new.sha(new.ROOT/'protocol.json'),
        rows=total_rows,scores=total_scores,chunks=migrated,journals=journals,
        change='Only two exhausted sample compute budgets become explicit NULL support; memory/disk/browser errors remain fatal. CPU workers4->16.',
        unchanged='All completed masks and scores; full pool, layers, quotas, training argv and20GiB reserve'))
    print('Preserved',total_rows,'CPU rows;',total_scores,'GPU scores;',sum(j['rows'] for j in journals),'journal rows',flush=True)


def launch():
    new.guard()
    for name in ['cpu_preflight_validation.json','recovery_tests.json']:
        validation=new.read(new.ROOT/name)
        assert validation['state']=='passed' and validation['protocol_sha256']==new.sha(new.ROOT/'protocol.json')
    assert new.read(new.ROOT/'migration.json')['state']=='completed'
    superseded=[]
    for name in ['830_midfocus_r2_select','840_midfocus_r2_validate_training',
                 '850_train_vinci_focus_r2_bottom_mid17_20','850_train_vinci_focus_r2_top_mid17_20']:
        path=new.RUNS/'status'/(name+'.json')
        if path.exists():
            assert new.read(path)['state']=='superseded';continue
        queue=new.RUNS/'queue'/(name+'.json');assert queue.exists()
        atomic_json(path,dict(id=name,state='superseded',kind=new.read(queue)['kind'],no_process_started=True,
            finished_at=time.time(),reason='Replaced by bounded-render20261113 r3 recovery; preserve original failures',
            replacement_root=str(new.ROOT),original_queue_sha256=new.sha(queue)))
        superseded.append(name)
    # Frozen producer code also registers ready cached chunks. Complete these
    # metadata-only queue entries explicitly, without allocating a GPU again.
    reused=0
    for entry in new.read(new.ROOT/'migration.json')['chunks']:
        if not entry['scores']:continue
        name='810_midfocus_r3_score_'+entry['name']
        path=new.RUNS/'status'/(name+'.json')
        if path.exists():continue
        metadata,_,score=new.chunk_paths(entry['name'])
        result=new.read(score)
        assert result['metadata_sha256']==new.sha(metadata)
        assert result['protocol_sha256']==new.sha(new.ROOT/'protocol.json')
        atomic_json(path,dict(id=name,state='succeeded',kind='gpu',returncode=0,
            finished_at=time.time(),no_process_started=True,gpu_indices=[],gpu_uuids=[],
            cached_score_reused=True,score_sha256=new.sha(score),reused_from=result['reused_from']))
        reused+=1
    # Submit here: the frozen main's historical training job label retained r2.
    # All r3 producers/verifiers are unchanged; new train IDs avoid that collision.
    for producer in range(new.PRODUCERS):
        new.job(f'800_midfocus_r3_render{producer}','cpu',['render','--producer',str(producer)])
    new.job('830_midfocus_r3_select','cpu',['select'],
        [f'820_midfocus_r3_verify_producer{i}' for i in range(new.PRODUCERS)])
    new.job('840_midfocus_r3_validate_training','cpu',['validate'],['830_midfocus_r3_select'])
    train_jobs=[]
    for arm in ['top','bottom']:
        name=f'850_train_vinci_focus_r3_{arm}_mid17_20';train_jobs.append(name)
        path=new.RUNS/'queue'/(name+'.json')
        spec=dict(kind='gpu',gpus=1,min_free_gib=20,depends_on=['840_midfocus_r3_validate_training'],
            argv=[str(new.PY),'-u',str(new.CODE/'train_midfocus_20261113.py'),'--manifest',
                  str(new.MANIFESTS/f'vinci_focus_{arm}_mid17_20.json')],
            monitor_stall_seconds=43200,env={'IMAGE_MIN_TOKEN_NUM':'64','IMAGE_MAX_TOKEN_NUM':'1024'})
        if path.exists():assert new.read(path)==spec
        else:atomic_json(path,spec)
    atomic_json(new.ROOT/'launch.json',dict(state='submitted',timestamp=time.time(),train_jobs=train_jobs,
        max_gpus=6,disk_reserve_gib=20,cached_score_jobs_completed_without_gpu=reused))
    atomic_json(new.ROOT/'recovery_launch.json',dict(state='submitted',timestamp=time.time(),
        superseded_pending_jobs=superseded,migration_sha256=new.sha(new.ROOT/'migration.json'),
        validation_sha256=new.sha(new.ROOT/'cpu_preflight_validation.json'),
        tests_sha256=new.sha(new.ROOT/'recovery_tests.json'),training_has_not_started_yet=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','launch'])
    args=parser.parse_args();globals()[args.mode]()
