"""Bounded CPU rendering with per-record timeout and explicit failure states."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from runtime import atomic_json
import time
import argparse


def run(sample):
    directory=Path(sample['output'])
    status=directory/'render_status.json'
    if status.exists():return
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
    env['PLAYWRIGHT_BROWSERS_PATH']='/home/xzy/.cache/ms-playwright'
    env['OMP_NUM_THREADS']='2';env['OPENBLAS_NUM_THREADS']='2'
    argv=['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',
          '/storage/zjs/code/selection_v2/render_example.py',str(directory/'sample.json')]
    with open(directory/'render.log','w') as log:
        proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:proc.wait(timeout=420)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            atomic_json(status,dict(state='render_timeout',focus_support='unsupported_render',timeout_seconds=420))
    if not status.exists():
        atomic_json(status,dict(state='render_worker_failure',focus_support='pending_infrastructure',returncode=proc.returncode))
    result=json.loads(status.read_text())
    print(sample['id'],result['state'],'aligned='+str(result.get('alignment_verified',False)),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='/storage/zjs/res/selection_v2/visibility/examples/manifest.json')
    args=parser.parse_args()
    path=Path(args.manifest)
    manifest=json.loads(path.read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,manifest['examples']))
    states={sample['id']:json.loads((Path(sample['output'])/'render_status.json').read_text())
            for sample in manifest['examples']}
    report='rendering_report.json' if path.name=='manifest.json' else path.stem+'.rendering_report.json'
    atomic_json(path.parent/report,
                dict(state='finished',total=len(states),results=states))
    status=Path('/storage/zjs/res/selection_v2/runs/status/05_render_examples.json')
    if status.exists() and path.parent.name=='examples':
        current=json.loads(status.read_text())
        current.update(state='succeeded',finished_at=time.time(),returncode=0)
        atomic_json(status,current)


if __name__=='__main__':main()
