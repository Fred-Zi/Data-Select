"""Apply explicit user VFL priority, checkpoint pause, and automatic Vinci resume."""
import argparse
import os
from pathlib import Path
import signal
import time
from vfl_size_common_20261113b import *
import vfl_priority_20261113 as priority

RECEIPT=ROOT/'priority_transition.json'
ARCHIVE=ROOT/'priority_queue_archive'


def stop():
    guard();assert not RECEIPT.exists(),'Priority transition already recorded'
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for path in (RUNS/'status').glob('*.json'):
        status=read(path);name=path.stem
        if status['state']!='running':continue
        vinci=(name.startswith('800_midfocus_r3_window') or name.startswith('810_midfocus_r3_score_'))
        vfl=name in ['930_vfl_size_r3_dev_generate0','930_vfl_size_r3_dev_generate1']
        if not (vinci or vfl):continue
        pid=status['pid'];assert os.getpgid(pid)==pid
        command=Path(f'/proc/{pid}/cmdline').read_bytes()
        assert b'/storage/zjs/code/selection_v2/' in command
        jobs.append(dict(name=name,status=status,resume_after_vfl=vinci))
    assert sum(j['name'].startswith('800_midfocus_r3_window') for j in jobs)==2
    count=len(list((ROOT/'dev/generations').glob('*/*.json')))
    atomic_json(RECEIPT,dict(state='checkpointed_before_priority_stop',timestamp=time.time(),jobs=jobs,
        completed_dev_outputs=count,protocol_sha256=sha(ROOT/'protocol.json'),
        authority='User: prioritize VFL',policy='Keep committed rows/outputs. Scheduling only; unchanged generation, metrics, layers and full test protocol.'))
    for entry in jobs:os.killpg(entry['status']['pid'],signal.SIGTERM)
    print('Preserved',count,'VFL outputs; checkpoint-paused own Vinci CPU and prior VFL GPU process groups',flush=True)


def supersede(name,reason):
    path=RUNS/'status'/(name+'.json')
    queue=RUNS/'queue'/(name+'.json')
    if path.exists():
        old=read(path)
        assert old['state']!='running'
        if old['state']=='succeeded':return
        atomic_json(ARCHIVE/(name+'_exit_status.json'),old)
    else:old=dict(id=name,kind=read(queue)['kind'],no_process_started=True)
    atomic_json(path,dict(old,state='superseded',reason=reason,finished_at=time.time()))


def submit_priority(name,kind,mode,split,worker=None,deps=(),validate_mode=None):
    argv=['--mode',mode,'--split',split]
    if worker is not None:argv+=['--worker',str(worker)]
    if validate_mode:argv+=['--validate-mode',validate_mode]
    return submit(name,kind,'vfl_priority_20261113.py',argv,deps)


def change_dependencies(name,deps):
    path=RUNS/'queue'/(name+'.json')
    assert not (RUNS/'status'/(name+'.json')).exists(),'Cannot change an executed job'
    old=read(path);backup=ARCHIVE/(name+'_original_queue.json')
    if not backup.exists():atomic_json(backup,old)
    revised=dict(old,depends_on=list(deps));atomic_json(path,revised)
    return dict(id=name,original_queue_sha256=sha(backup),new_queue_sha256=sha(path))


def launch():
    guard();receipt=read(RECEIPT)
    for entry in receipt['jobs']:
        assert not Path('/proc/'+str(entry['status']['pid'])).exists(),entry['name']
        assert read(RUNS/'status'/(entry['name']+'.json'))['state']!='running','Wait for supervisor exit reconciliation'
    atomic_json(ROOT/'priority_scheduling.json',dict(state='frozen_before_priority_execution',timestamp=time.time(),
        script_sha256=sha(priority.__file__),numerical_protocol_sha256=sha(ROOT/'protocol.json'),
        gpu_workers=6,cpu_evaluator_workers=4,tests=2,max_project_gpus=6,disk_reserve_gib=20,
        authority='User explicitly prioritized VFL',
        policy='Per-pair exclusive locks; original frozen generate/scan methods unchanged. Preserve outputs, cap, prompts and metrics. Pause Vinci at committed checkpoints until final VFL report.'))
    paused=[]
    for entry in receipt['jobs']:
        name=entry['name'];path=RUNS/'status'/(name+'.json');old=read(path)
        atomic_json(ARCHIVE/(name+'_exit_status.json'),old)
        if entry['resume_after_vfl']:
            atomic_json(path,dict(old,state='paused_for_vfl',paused_at=time.time(),
                reason='User prioritized VFL; preserve checkpoint; automatic resume after980 final report'))
            paused.append(name)
        else:supersede(name,'Replaced by six workers with pair locks, preserving every completed output')
    # Producers are now stopped; hold any just-published unstarted Vinci GPU jobs.
    for queue in (RUNS/'queue').glob('810_midfocus_r3_score_*.json'):
        path=RUNS/'status'/queue.name
        if path.exists():continue
        atomic_json(path,dict(id=queue.stem,kind='gpu',state='paused_for_vfl',no_process_started=True,
            paused_at=time.time(),reason='VFL priority until final report'))
        paused.append(queue.stem)
    receipt.update(state='launching',paused_vinci_jobs=paused)
    atomic_json(RECEIPT,receipt)
    for name in ['940_vfl_size_r3_dev_evaluate0','940_vfl_size_r3_dev_evaluate1',
                 '960_vfl_size_r3_test_scan0','960_vfl_size_r3_test_scan1',
                 '961_vfl_size_r3_test_generate0','961_vfl_size_r3_test_generate1',
                 '970_vfl_size_r3_test_evaluate0','970_vfl_size_r3_test_evaluate1',
                 '971_vfl_size_r3_test_judge0','971_vfl_size_r3_test_judge1']:
        supersede(name,'Replaced by VFL-priority worker pipeline; numerical protocol unchanged')
    generation=[submit_priority(f'100_vfl_priority_dev_generate{i}','gpu','generate','dev',i,
        deps=['920_vfl_size_r3_freeze_layers','903_vfl_size_r3_pilot_report']) for i in range(6)]
    valid=submit_priority('110_vfl_priority_dev_validate','cpu','validate','dev',deps=generation)
    evaluated=submit_priority('120_vfl_priority_dev_evaluate','cpu','evaluate_group','dev',deps=[valid])
    changes=[change_dependencies('950_vfl_size_r3_freeze_metrics',[evaluated])]
    tg=[];ts=[]
    for i in range(6):
        tg.append(submit_priority(f'130_vfl_priority_test_{2*i:02d}_generate','gpu','generate','test',i,deps=['950_vfl_size_r3_freeze_metrics']))
        ts.append(submit_priority(f'130_vfl_priority_test_{2*i+1:02d}_scan','gpu','scan','test',i,deps=['950_vfl_size_r3_freeze_metrics']))
    gv=submit_priority('140_vfl_priority_test_generation_validate','cpu','validate','test',deps=tg)
    sv=submit_priority('141_vfl_priority_test_scan_validate','cpu','validate','test',deps=ts,validate_mode='scan')
    ev=submit_priority('150_vfl_priority_test_evaluate','cpu','evaluate_group','test',deps=[gv])
    judges=[submit_priority(f'160_vfl_priority_test_judge{i}','gpu','judge','test',i,
        deps=[gv,'904_vfl_size_r3_judge_calibration']) for i in range(6)]
    jv=submit_priority('170_vfl_priority_test_judge_validate','cpu','validate','test',deps=judges,validate_mode='judge')
    changes.append(change_dependencies('980_vfl_size_r3_final_report',[ev,sv,jv]))
    submit('200_resume_vinci_after_vfl','cpu','launch_vfl_priority_20261113.py',['resume'],['980_vfl_size_r3_final_report'])
    receipt.update(state='submitted',submitted_at=time.time(),changed_dependencies=changes,
        worker_script_sha256=sha(priority.__file__),gpu_workers=6,cpu_evaluator_workers=4,
        automatic_vinci_resume_job='200_resume_vinci_after_vfl')
    atomic_json(RECEIPT,receipt)
    print('Submitted six GPU workers, four CPU evaluators, unchanged dev/test gates, and automatic Vinci resume',flush=True)


def resume():
    guard();receipt=read(RECEIPT)
    assert read(RUNS/'status/980_vfl_size_r3_final_report.json')['state']=='succeeded'
    resumed=[]
    for name in receipt['paused_vinci_jobs']:
        path=RUNS/'status'/(name+'.json')
        if not path.exists():continue
        status=read(path)
        assert status['state']=='paused_for_vfl',status
        path.replace(ARCHIVE/(name+'_paused_until_vfl_complete.json'))
        resumed.append(name)
    atomic_json(ROOT/'vinci_resumed_after_vfl.json',dict(state='submitted',timestamp=time.time(),
        jobs=resumed,committed_checkpoints_preserved=True,authority='Restore task scheduling after prioritized VFL'))
    print('VFL final report complete; resumed Vinci checkpoints',resumed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['stop','launch','resume'])
    args=parser.parse_args();globals()[args.mode]()
