"""Scheduling-only VFL acceleration; preserve frozen methods and existing results."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import subprocess
import time
from vfl_size_common_20261113b import CODE,ROOT,RUNS,PY,guard,read,sha,atomic_json,budget

GPU_WORKERS=6
CPU_WORKERS=4


def scheduling_guard():
    guard();spec=read(ROOT/'priority_scheduling.json')
    assert spec['script_sha256']==sha(__file__)
    return spec


def layer_arms(pair,split):
    if split=='pilot':return [-1,6,18,30]
    frozen=read(ROOT/'dev_frozen.json')
    assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    return frozen['generation_layers'][pair['task']]


def expected_paths(pair,split,mode):
    if mode=='scan':return [ROOT/split/'scan'/(pair['id']+'_'+side+'.json') for side in ['a','b']]
    return [ROOT/split/'generations'/f'L{layer}'/(pair['id']+'_'+side+'.json')
        for side in ['a','b'] for layer in layer_arms(pair,split)]


def complete(pair,split,mode):
    paths=expected_paths(pair,split,mode)
    if not all(p.exists() for p in paths):return False
    for p in paths:assert read(p)['protocol_sha256']==sha(ROOT/'protocol.json'),p
    return True


@contextmanager
def claim(lock):
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False;return
        try:yield True
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def pair_worker(mode,split,worker):
    scheduling_guard()
    from vfl_size_gpu_20261113b import SizeVFL
    import vfl_size_gpu_20261113b as frozen
    pairs=frozen.manifest(split)
    if all(complete(pair,split,mode) for pair in pairs):
        print('All pair outputs already complete',split,mode,worker,flush=True)
        return
    # Distribute indivisible pairs only. All layers, directions, prompts and
    # outputs for each pair still use the original frozen implementation.
    vfl=SizeVFL();original_manifest=frozen.manifest;original_shards=frozen.SHARDS
    finished=0
    try:
        frozen.SHARDS=1
        for pair in pairs:
            budget()
            if complete(pair,split,mode):continue
            lock=ROOT/'priority_locks'/split/mode/(pair['id']+'.lock')
            with claim(lock) as owned:
                if not owned or complete(pair,split,mode):continue
                frozen.manifest=lambda requested,current=pair: [current] if requested==split else original_manifest(requested)
                getattr(frozen,mode)(vfl,split,0)
                assert complete(pair,split,mode)
                finished+=1
                atomic_json(ROOT/'progress'/f'priority_{mode}_{split}_{worker}.json',dict(state='running',
                    last=pair['id'],completed_pairs=finished,worker=worker,timestamp=time.time(),
                    numerical_protocol_sha256=sha(ROOT/'protocol.json')))
    finally:
        frozen.manifest=original_manifest;frozen.SHARDS=original_shards
    atomic_json(ROOT/'progress'/f'priority_{mode}_{split}_{worker}.json',dict(state='completed',
        completed_pairs=finished,worker=worker,timestamp=time.time()))


def judge_worker(split,worker):
    scheduling_guard()
    import vfl_size_gpu_20261113b as frozen
    frozen.SHARDS=GPU_WORKERS
    vfl=frozen.SizeVFL();frozen.judge(vfl,split,worker)


def evaluate_worker(split,worker):
    scheduling_guard()
    import vfl_size_cpu_20261113b as frozen
    frozen.SHARDS=CPU_WORKERS
    frozen.evaluate(split,worker)


def evaluate_group(split):
    scheduling_guard()
    # This parent is a CUDA-disabled CPU job; children inherit that restriction.
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    children=[]
    try:
        for worker in range(CPU_WORKERS):
            children.append(subprocess.Popen([PY,'-u',str(Path(__file__).resolve()),'--mode','evaluate',
                '--split',split,'--worker',str(worker)]))
        failed=[]
        for worker,child in enumerate(children):
            code=child.wait()
            if code:failed.append((worker,code))
        assert not failed,('CPU evaluation failed; keep all outputs',failed)
        validate(split,'evaluate')
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        for child in children:child.wait()


def validate(split,mode):
    scheduling_guard();pairs=read(ROOT/f'{split}_manifest.json')['pairs']
    expected=[]
    for pair in pairs:
        paths=expected_paths(pair,split,'generate' if mode in ['evaluate','judge'] else mode)
        for path in paths:
            if mode=='evaluate':path=ROOT/split/'evaluations'/path.parent.name/path.name
            elif mode=='judge':path=ROOT/split/'judge'/path.parent.name/path.name
            assert path.exists(),('Missing output',str(path))
            row=read(path)
            if mode!='judge':assert row['protocol_sha256']==sha(ROOT/'protocol.json')
            expected.append(str(path))
    atomic_json(ROOT/f'priority_{split}_{mode}_validation.json',dict(state='passed',expected=len(expected),
        protocol_sha256=sha(ROOT/'protocol.json'),timestamp=time.time()))
    print('validated',split,mode,len(expected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['generate','scan','judge','evaluate','evaluate_group','validate'],required=True)
    parser.add_argument('--split',choices=['dev','test'],required=True)
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--validate-mode',choices=['generate','scan','evaluate','judge'],default='generate')
    args=parser.parse_args()
    if args.mode in ['generate','scan']:pair_worker(args.mode,args.split,args.worker)
    elif args.mode=='judge':judge_worker(args.split,args.worker)
    elif args.mode=='evaluate':evaluate_worker(args.split,args.worker)
    elif args.mode=='evaluate_group':evaluate_group(args.split)
    else:validate(args.split,args.validate_mode)
