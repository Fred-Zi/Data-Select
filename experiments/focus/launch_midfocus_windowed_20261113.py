"""Checkpoint-preserving scheduler replacement; no numerical protocol changes."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import sqlite3
import time
import midfocus_windowed_20261113 as window
import vinci_midfocus_20261113 as run
from runtime import atomic_json


def stop():
    run.guard()
    assert window.WINDOW==window.WORKERS==8
    receipt=run.ROOT/'windowed_transition.json'
    assert not receipt.exists(), 'Do not stop resumed workers twice'
    stopped=[]
    for i in range(run.PRODUCERS):
        name=f'800_midfocus_r3_render{i}';status=run.read(run.RUNS/'status'/(name+'.json'))
        assert status['state']=='running' and status['argv'][2].endswith('vinci_midfocus_20261113.py')
        pid=status['pid'];assert os.getpgid(pid)==pid
        with sqlite3.connect('file:'+str(run.ROOT/'journal'/f'producer{i}.sqlite')+'?mode=ro',uri=True) as db:
            rows=db.execute('SELECT COUNT(*) FROM completed').fetchone()[0]
        stopped.append(dict(job=name,previous_status=status,partial_journal_rows=rows))
    atomic_json(receipt,dict(state='checkpointed_before_stop',timestamp=time.time(),jobs=stopped,
        reason='Sequential chunk barrier left13/16 workers idle; replace scheduling only',
        scientific_protocol_sha256=run.sha(run.ROOT/'protocol.json')))
    for entry in stopped:os.killpg(entry['previous_status']['pid'],signal.SIGTERM)
    print('Stopped only own CPU process groups; committed journals retained',flush=True)


def launch():
    run.guard()
    transition=run.read(run.ROOT/'windowed_transition.json')
    for entry in transition['jobs']:
        assert not Path('/proc/'+str(entry['previous_status']['pid'])).exists(),entry
        path=run.RUNS/'status'/(entry['job']+'.json')
        status=run.read(path)
        assert status['state']!='running','Wait for shared supervisor to record process exit'
    protocol=dict(state='frozen_before_windowed_execution',timestamp=time.time(),
        script=str(Path(window.__file__).resolve()),script_sha256=run.sha(window.__file__),
        numerical_protocol_sha256=run.sha(run.ROOT/'protocol.json'),workers_per_producer=8,
        producers=2,open_chunks_per_producer=8,tests=2,
        policy='Identical render_one, per-row deadline, masks, Focus scores, IDs and training quotas. Publish ready chunks out of order; canonical IDs retained. SQLite checkpoint every row.')
    path=run.ROOT/'scheduling_protocol.json'
    if path.exists():assert run.read(path)['script_sha256']==protocol['script_sha256']
    else:atomic_json(path,protocol)
    for i,entry in enumerate(transition['jobs']):
        path=run.RUNS/'status'/(entry['job']+'.json')
        status=run.read(path)
        if status['state']!='superseded':
            atomic_json(run.ROOT/'diagnostics'/(entry['job']+'_before_window.json'),status)
            atomic_json(path,dict(status,state='superseded',reason='Checkpoint-preserving windowed CPU scheduler replacement',
                replacement_job=f'800_midfocus_r3_window{i}',original_exit_status=str(run.ROOT/'diagnostics'/(entry['job']+'_before_window.json'))))
        name=f'800_midfocus_r3_window{i}';old=run.read(run.RUNS/'queue'/(entry['job']+'.json'))
        spec=dict(old,argv=[str(run.PY),'-u',str(Path(window.__file__).resolve()),'--producer',str(i)])
        queue=run.RUNS/'queue'/(name+'.json')
        if queue.exists():assert run.read(queue)==spec
        else:atomic_json(queue,spec)
    atomic_json(run.ROOT/'windowed_launch.json',dict(state='submitted',timestamp=time.time(),
        jobs=[f'800_midfocus_r3_window{i}' for i in range(2)],scheduling_protocol_sha256=run.sha(run.ROOT/'scheduling_protocol.json'),
        downstream='Existing r3 verify -> select -> validate -> top/bottom LoRA jobs',train_started=False))
    print('Windowed2x8 CPU pipeline submitted with all partial journals preserved',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['stop','launch'])
    args=parser.parse_args();globals()[args.mode]()
