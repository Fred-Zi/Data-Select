"""Small persistent CPU/GPU queue. No shell interpolation or busy-GPU sharing.

Submit JSON jobs to runs/queue/*.json, run this supervisor once. Jobs must set
kind=cpu|gpu; all GPU children are accounted for until exit, including validation.
CPU workers are independent of CUDA and get CUDA_VISIBLE_DEVICES=''.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid

ROOT = Path('/storage/zjs/res/selection_v2')


def disk_reserve_gib(spec=None):
    """Latest explicit user resource policy overrides historical queue specs."""
    path = Path('/storage/zjs/code/selection_v2/resource_policy.json')
    if path.exists():
        policy = json.loads(path.read_text())
        value = float(policy['disk_reserve_gib'])
        if value < 20:
            raise ValueError('User-authorized reserve must remain at least20GiB')
        return value
    return (spec or {}).get('min_free_gib', 100)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def update_protocol(section, changes):
    path = Path('/storage/zjs/code/selection_v2/protocol.json')
    with open(path.with_suffix('.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = json.loads(path.read_text())
        protocol[section].update(changes)
        atomic_json(path, protocol)


def inventory():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used',
                                   '--format=csv,noheader,nounits'], text=True,timeout=15)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader'], text=True,timeout=15)
    occupied = {line.split(',')[0].strip() for line in apps.splitlines() if line.strip()}
    return [dict(index=int(v[0]), uuid=v[1], name=v[2], memory_mib=int(v[3]),
                 occupied=v[1] in occupied)
            for line in out.splitlines() if (v := [s.strip() for s in line.split(',')])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--max-gpus', type=int, default=6)
    parser.add_argument('--cpu-jobs', type=int, default=2)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not 0 < args.max_gpus <= 6:
        raise ValueError('User-authorized concurrency is at most six GPUs')
    root = args.root
    for d in ('queue', 'logs', 'status'):
        (root / 'runs' / d).mkdir(parents=True, exist_ok=True)
    lock = open(root / 'runs/supervisor.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    active = {}
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while True:
        for name, job in list(active.items()):
            rc = job['process'].poll()
            if rc is None:
                continue
            job['log'].close()
            status = job['status']
            status.update(state='succeeded' if rc == 0 else 'failed', returncode=rc,
                          finished_at=time.time())
            atomic_json(root / 'runs/status' / (name + '.json'), status)
            print(json.dumps(status), flush=True)
            del active[name]
        try:
            gpus = inventory()
            probe_error = None
        except Exception as exc:
            gpus, probe_error = [], str(exc)
        owned = {g for j in active.values() for g in j['status']['gpu_uuids']}
        free = [g for g in gpus if 'RTX 4090' in g['name'] and not g['occupied']
                and g['memory_mib'] < 128 and g['uuid'] not in owned]
        free = free[:max(0, args.max_gpus - len(owned))]
        pending = []
        if not stopping:
            for path in sorted((root / 'runs/queue').glob('*.json')):
                name = path.stem
                status_path = root / 'runs/status' / (name + '.json')
                if name in active or status_path.exists():
                    continue
                spec = json.loads(path.read_text())
                if spec['kind'] not in ('cpu', 'gpu'):
                    raise ValueError(f'Invalid kind: {name}')
                pending.append(name)
                if not all((root / 'runs/status' / (dep + '.json')).exists()
                           and json.loads((root / 'runs/status' / (dep + '.json')).read_text())['state'] == 'succeeded'
                           for dep in spec.get('depends_on', [])):
                    continue
                if spec.get('requires_gates'):
                    protocol = json.loads(Path(spec['protocol']).read_text())
                    if not all(protocol['quality_gates'].get(g, False) for g in spec['requires_gates']):
                        continue
                if shutil.disk_usage(root).free < disk_reserve_gib(spec) * 1024**3:
                    continue
                need = int(spec.get('gpus', 1)) if spec['kind'] == 'gpu' else 0
                if need and len(free) < need:
                    continue
                if not need and sum(j['status']['kind'] == 'cpu' for j in active.values()) >= args.cpu_jobs:
                    continue
                # Recheck immediately before launching to reduce races with other users.
                chosen = free[:need]
                if need:
                    fresh = {g['uuid']: g for g in inventory()}
                    if any(fresh[g['uuid']]['occupied'] for g in chosen):
                        continue
                env = os.environ.copy()
                env.update({'CUDA_VISIBLE_DEVICES': ','.join(g['uuid'] for g in chosen),
                            'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
                            'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                            'PYTHONUNBUFFERED': '1', 'HF_HOME': '/storage/zjs/hf_home'})
                env.update(spec.get('env', {}))
                # Never permit a job-specific env override to bypass GPU ownership.
                env['CUDA_VISIBLE_DEVICES'] = ','.join(g['uuid'] for g in chosen)
                log = open(root / 'runs/logs' / (name + '.log'), 'a', buffering=1)
                proc = subprocess.Popen(spec['argv'], cwd=spec.get('cwd', '/storage/zjs'),
                                        env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                status = dict(id=name, kind=spec['kind'], state='running', pid=proc.pid,
                              started_at=time.time(), gpu_uuids=[g['uuid'] for g in chosen],
                              gpu_indices=[g['index'] for g in chosen], argv=spec['argv'])
                atomic_json(status_path, status)
                active[name] = dict(process=proc, status=status, log=log)
                free = free[need:]
                print(json.dumps(status), flush=True)
        atomic_json(root / 'runs/resource_status.json', dict(
            timestamp=time.time(), supervisor_pid=os.getpid(), active=list(active),
            pending=pending, gpu_inventory=gpus, gpu_probe_error=probe_error,
            disk_free_gib=round(shutil.disk_usage(root).free / 1024**3, 2),
            disk_reserve_gib=disk_reserve_gib(),
            max_gpus=args.max_gpus, stopping=stopping))
        if (stopping or args.once) and not active:
            break
        time.sleep(10)


if __name__ == '__main__':
    main()
