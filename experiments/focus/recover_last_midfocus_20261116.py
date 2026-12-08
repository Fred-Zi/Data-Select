"""Isolate the last pending render; retain frozen scoring and selection contracts."""
import argparse
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

import numpy as np
import vinci_midfocus_20261113 as run
from runtime import atomic_json

SID = 1146187
FOLDER = run.ROOT / 'last_sample_recovery_20261116'


def child():
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    run.guard()
    raw, key, task = run.record(SID)
    # Start the external render budget after input loading, as in frozen render_one.
    atomic_json(FOLDER/'child_ready.json', dict(pid=os.getpid(), timestamp=time.time()))
    report, target = run.render_one(SID)
    if target is not None:
        np.save(FOLDER/'target.npy', target, allow_pickle=False)
    atomic_json(FOLDER/'result.json', dict(report=report, has_target=target is not None))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    run.guard();run.reserve(2);FOLDER.mkdir(exist_ok=True)
    receipt=run.read(FOLDER/'receipt.json')
    assert receipt['script_sha256']==run.sha(__file__)
    # The original producer was stopped only after its255 committed rows were retained.
    state=run.read(run.RUNS/'status/800_midfocus_r3_window1.json')
    assert state['state']=='paused_for_last_sample_recovery'
    diagnostics=[]
    for attempt in range(2):
        ready=FOLDER/'child_ready.json';result=FOLDER/'result.json'
        for p in [ready,result]:
            if p.exists():p.replace(FOLDER/(p.stem+f'_before_attempt{attempt+1}.json'))
        with (FOLDER/f'attempt{attempt+1}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--child'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            started=time.monotonic();render_started=None
            try:
                while proc.poll() is None:
                    if render_started is None and ready.exists():render_started=time.monotonic()
                    elapsed=time.monotonic()-(render_started if render_started is not None else started)
                    cap=420 if render_started is not None else 300
                    if elapsed>=cap:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        if render_started is None:raise RuntimeError('Input loading infrastructure exceeded300s; do not assign unsupported')
                        diagnostics.append(dict(attempt=attempt+1,render_wall_seconds=elapsed,
                                                reason='external420s_render_budget_exhausted',log=str(FOLDER/f'attempt{attempt+1}.log')))
                        atomic_json(FOLDER/'attempts.json',diagnostics)
                        break
                    time.sleep(1)
                else:
                    assert proc.returncode==0,('Render child failed; investigate infrastructure',proc.returncode)
                if result.exists():break
            finally:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    if result.exists():
        value=run.read(result);report=value['report']
        target=np.load(FOLDER/'target.npy',allow_pickle=False) if value['has_target'] else None
    else:
        assert len(diagnostics)==2
        raw,key,task=run.record(SID)
        report=dict(id=SID,key=key,task=task,state='unsupported',
                    reason='render_compute_budget_exhausted_after_two_attempts',render_budget_attempts=diagnostics,
                    external_deadline_enforcement=True)
        target=None
    assert report['id']==SID
    db=sqlite3.connect(run.ROOT/'journal/producer1.sqlite');data=None
    if target is not None:
        buf=io.BytesIO();np.save(buf,target,allow_pickle=False);data=buf.getvalue()
    assert db.execute('SELECT COUNT(*) FROM completed WHERE id=?',(SID,)).fetchone()[0]==0
    db.execute('INSERT INTO completed VALUES(?,?,?)',(SID,json.dumps(report,ensure_ascii=False),data));db.commit();db.close()
    atomic_json(FOLDER/'completed.json',dict(state='completed',report=report,diagnostics=diagnostics,timestamp=time.time()))
    status=run.RUNS/'status/800_midfocus_r3_window1.json'
    assert run.read(status)['state']=='paused_for_last_sample_recovery'
    status.replace(FOLDER/'producer_paused_status.json')
    print('Committed last sample and re-enabled original producer; full-pool score/select/validate/SFT dependencies retained',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');a=p.parse_args()
    child() if a.child else main()
