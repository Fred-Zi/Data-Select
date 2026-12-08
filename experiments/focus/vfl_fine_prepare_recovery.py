"""Infrastructure-only retry; frozen metric/selection/GPU code is unchanged."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import vfl_fine_cpu as fine
from layer_study_cpu import valid_render, RenderInfrastructureError
from runtime import atomic_json


def render(code, task, image):
    # A slow browser startup is infrastructure, not a failed generated answer.
    for attempt in range(3):
        fine.gate()
        argv=[fine.PY, str(fine.CODE/'layer_study_cpu.py'), '--mode','render',
              '--code',str(code),'--task',task,'--image',str(image)]
        proc=subprocess.Popen(argv,cwd=str(Path(code).parent),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
        try:
            stdout,stderr=proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.communicate()
            print('browser infrastructure timeout retry',code,attempt+1,flush=True)
            continue
        if proc.returncode==0:
            assert valid_render(Path(image))
            return fine.read(Path(image).with_suffix('.render.json'))
        transient=any(s in stderr for s in ['Browser closed unexpectedly','BrowserType.launch:',
            'Target page, context or browser has been closed','Unable to capture screenshot'])
        if not transient:raise RuntimeError(stderr[-2000:])
        print('browser infrastructure retry',code,attempt+1,stderr[-500:],flush=True)
    raise RenderInfrastructureError(f'Failed after3 CPU180s attempts: {code}')


def ready():
    protocol=fine.read(fine.ROOT/'protocol.json')
    for name,digest in protocol['scripts'].items():assert fine.sha(fine.CODE/name)==digest
    manifest=fine.read(fine.ROOT/'dev_manifest.json')
    assert len(manifest['pairs'])==96
    for pair in manifest['pairs']:
        for side in ['a','b']:
            value=pair[side]
            assert fine.sha(value['code'])==value['code_sha256']
            assert fine.sha(value['image'])==value['image_sha256']
    assert fine.read(fine.ROOT/'metric_validation.json')['state']=='passed'
    atomic_json(fine.ROOT/'dev_readiness.json',dict(state='passed',pairs=96,
        protocol_sha256=fine.sha(fine.ROOT/'protocol.json'),changed_scientific_protocol=False))


def setup():
    assert fine.read(fine.QUEUE.parent/'status/510_fine_prepare.json')['state']=='failed'
    moved=[];folder=fine.QUEUE.parent/'withdrawn_fine_prepare_timeout_20261103';folder.mkdir(exist_ok=True)
    for name in ['520_fine_dev_0','520_fine_dev_1','530_fine_freeze','540_fine_test_0','540_fine_test_1','550_fine_report']:
        src=fine.QUEUE/(name+'.json')
        if src.exists():
            assert not (fine.QUEUE.parent/'status'/(name+'.json')).exists()
            src.rename(folder/src.name);moved.append(name)
    specs=[]
    def job(name,kind,argv,deps=()):
        spec=dict(kind=kind,min_free_gib=20,monitor_stall_seconds=7200,depends_on=list(deps),argv=[fine.PY,'-u',*argv])
        if kind=='gpu':spec['gpus']=1
        fine.immutable(fine.QUEUE/(name+'.json'),spec);specs.append(name)
    here=str(Path(__file__).resolve())
    job('510a_fine_dev_ready','cpu',[here,'--mode','ready'])
    job('510b_fine_prepare_retry','cpu',[here,'--mode','prepare'])
    dev=[]
    for i in range(2):
        n=f'521_fine_dev_{i}';dev.append(n)
        job(n,'gpu',[str(fine.CODE/'vfl_fine_gpu.py'),'--split','dev','--shard',str(i)],['510a_fine_dev_ready'])
    job('531_fine_freeze','cpu',[str(fine.CODE/'vfl_fine_cpu.py'),'--mode','freeze'],dev)
    test=[]
    for i in range(2):
        n=f'541_fine_test_{i}';test.append(n)
        job(n,'gpu',[str(fine.CODE/'vfl_fine_gpu.py'),'--split','test','--shard',str(i)],['531_fine_freeze','510b_fine_prepare_retry'])
    job('551_fine_report','cpu',[str(fine.CODE/'vfl_fine_cpu.py'),'--mode','report'],test+['511_fine_existing_outputs'])
    atomic_json(fine.ROOT/'infrastructure_retry.json',dict(reason='First new web render subprocess exceeded65s CPU timeout',
        timestamp=time.time(),original_failure_preserved=True,timeout_seconds=180,retries=3,
        no_scientific_protocol_change=True,dev_asset_audit_independent_of_test_render=True,
        old_pending_jobs_withdrawn=moved,new_jobs=specs,wrapper_sha256=fine.sha(__file__)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['setup','ready','prepare'],required=True)
    args=ap.parse_args()
    if args.mode=='prepare':fine.subprocess_render=render;fine.prepare()
    elif args.mode=='ready':ready()
    else:setup()
