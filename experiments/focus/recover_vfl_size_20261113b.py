"""New prompt protocol, exact reference reuse, no old generation/scan reuse."""
import argparse
import hashlib
from pathlib import Path
import shutil
import time
from vfl_size_common_20261113b import *

OLD=ROOT.with_name('vfl_size_20261111')


def prepare():
    original=read(OLD/'protocol.json')
    for name,digest in original['scripts'].items():
        assert sha(CODE/name)==digest,name
    ROOT.mkdir(parents=True,exist_ok=True)
    copied=[]
    for name in ['pilot_manifest.json','dev_manifest.json','test_manifest.json','split_audit.json',
                 'pilot_asset_audit.json','chart_complete.json','web_complete.json','area_examples.png']:
        source=OLD/name;dest=ROOT/name
        if not dest.exists():shutil.copyfile(source,dest)
        assert sha(source)==sha(dest)
        copied.append(dict(path=name,sha256=sha(source)))
    audit=read(ROOT/'split_audit.json');templates={};images={}
    seen=set()
    for split in ['dev','test']:
        path=ROOT/f'{split}_manifest.json';assert sha(path)==audit['manifests'][split]
        pairs=read(path)['pairs'];assert len(pairs)==192
        templates[split]={r['template_family'] for r in pairs}
        images[split]=set()
        for pair in pairs:
            assert pair['split']==split and split_of(pair['task'],pair['template_family'].split('/')[-1])==split
            assert abs(pair['change_fraction']/SIZES[pair['size']]-1)<=CALIPER+1e-12
            for side in ['a','b']:
                for field in ['image','code']:
                    source=pair[side][field]
                    if source not in seen:
                        assert sha(source)==pair[side][field+'_sha256'];seen.add(source)
                images[split].add(pair[side]['image_sha256'])
    assert not templates['dev']&templates['test'] and not images['dev']&images['test']
    protocol=freeze_protocol()
    atomic_json(ROOT/'migration.json',dict(state='passed',timestamp=time.time(),
        previous_protocol_sha256=sha(OLD/'protocol.json'),protocol_sha256=sha(ROOT/'protocol.json'),
        reused_assets=copied,verified_files=len(seen),scan_or_generation_results_reused=0,
        no_gt_generation_prefix=True,full192_pilot_required=True,dev_test_template_overlap=0,
        change='Compact image-only prompt with generic manual tick-label instruction; same model, input size,8192 cap, all matched arms and unchanged render evaluator. Rerun dev peak selection.'))
    for name in ['890_vfl_size_r3_assets_20261113','891_vfl_size_r3_pilot_assets']:
        path=RUNS/'status'/(name+'.json')
        if path.exists():assert read(path)['state']=='succeeded';continue
        atomic_json(path,dict(id=name,state='succeeded',kind='cpu',returncode=0,finished_at=time.time(),
            assets_reused_and_hash_verified=True,protocol_sha256=sha(ROOT/'protocol.json')))
    print('Verified reused384 pairs, unchanged dev/test split; no prior outcomes reused',flush=True)


def launch():
    guard();assert read(ROOT/'migration.json')['state']=='passed'
    superseded=[]
    for queue in sorted((RUNS/'queue').glob('*_vfl_size_*.json')):
        name=queue.stem
        if '_r3_' in name:continue
        status=RUNS/'status'/queue.name
        if status.exists():continue
        atomic_json(status,dict(id=name,state='superseded',kind=read(queue)['kind'],finished_at=time.time(),
            no_process_started=True,replacement_root=str(ROOT),original_queue_sha256=sha(queue),
            reason='New compact-prompt protocol; preserve failed original pilot and all old outcomes'))
        superseded.append(name)
    from vfl_size_cpu_20261113b import launch as submit_pipeline
    submit_pipeline()
    atomic_json(ROOT/'recovery_launch.json',dict(state='submitted',timestamp=time.time(),
        superseded_pending_jobs=superseded,protocol_sha256=sha(ROOT/'protocol.json'),
        old_results_preserved=True,pilot_must_pass_before_dev_scans_and_generation=True))
    print('Submitted new controls,192-output pilot and gated dev/test chain',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','launch'])
    args=parser.parse_args();globals()[args.mode]()
