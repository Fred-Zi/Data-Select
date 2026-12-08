"""A bounded, CPU-only asset service; GPU work stays in the shared scheduler."""
import os
import sys
import time
import traceback

from vfl_size_common_20261113b import *
from vfl_size_data_20261113b import prepare,finalize,contact_sheet


def status(name,state,**extra):
    path=RUNS/'status'/(name+'.json')
    previous=read(path) if path.exists() else {}
    atomic_json(path,dict(id=name,kind='cpu',state=state,pid=os.getpid(),
        started_at=previous.get('started_at',time.time()),gpu_uuids=[],gpu_indices=[],
        argv=[sys.executable,'-u',str(Path(__file__).resolve())],external_cpu_service=True,**extra))


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']='';guard();budget()
    name='890_vfl_size_r3_assets_20261113';pilot='891_vfl_size_r3_pilot_assets'
    status(name,'running');status(pilot,'running')
    try:
        for task in FAMILIES:prepare(task,limit=1)
        pairs=sum([read(ROOT/f'{t}_pilot_assets.json')['pairs'] for t in FAMILIES],[])
        assert len(pairs)==24 and all(p['split']=='dev' for p in pairs)
        atomic_json(ROOT/'pilot_manifest.json',dict(state='completed',split='pilot',pairs=pairs))
        atomic_json(ROOT/'pilot_asset_audit.json',dict(state='passed',manifest_sha256=sha(ROOT/'pilot_manifest.json'),pairs=24))
        contact_sheet(pairs)
        status(pilot,'succeeded',returncode=0,finished_at=time.time())
        for task in FAMILIES:prepare(task)
        finalize()
        status(name,'succeeded',returncode=0,finished_at=time.time())
    except BaseException as exc:
        status(name,'failed',returncode=1,finished_at=time.time(),error=repr(exc))
        if read(RUNS/'status'/(pilot+'.json'))['state']=='running':status(pilot,'failed',returncode=1,finished_at=time.time(),error=repr(exc))
        traceback.print_exc();raise
