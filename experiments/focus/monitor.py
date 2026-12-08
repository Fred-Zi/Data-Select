"""Persistent, bounded experiment monitoring; no LLM calls or external sends.

Only registered follow-ups and explicitly resumable transient retries launch.
Scientific gates, code/data and GPU ownership never change automatically.
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from runtime import atomic_json,disk_reserve_gib

ROOT=Path('/storage/zjs/res/selection_v2')
CODE=Path('/storage/zjs/code/selection_v2')


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def process_matches(pid,script):
    if not pid or not script:return False
    try:
        args=Path(f'/proc/{int(pid)}/cmdline').read_bytes().split(b'\0')
        return os.fsencode(str(script)) in args
    except (OSError,ValueError):return False


def job_entrypoint(status):
    argv=status.get('argv',[])
    return next((arg for arg in argv if str(arg).endswith(('.py','.sh'))),argv[0] if argv else None)


def retry_job(root,name,spec,status,state,now):
    policy=spec.get('monitor_recovery',{})
    if not policy.get('idempotent_resume'):return None
    limit=min(2,max(0,int(policy.get('retry_limit',0))))
    original=spec.get('monitor_original',name)
    attempts=state.setdefault('retries',{}).get(original,0)
    if attempts>=limit or now-status.get('finished_at',now)<policy.get('backoff_seconds',300):return None
    log=root/'runs/logs'/(name+'.log')
    if not log.exists():return None
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-65536));tail=stream.read().decode('utf-8',errors='replace')
    # OOM, bad source syntax and scientific assertion failures are not transient.
    if any(p in tail for p in ['OutOfMemoryError','CUDA out of memory','AssertionError','SyntaxError','IndentationError']):return None
    if not any(p in tail for p in policy.get('transient_patterns',[])):return None
    retry_name=f'{original}_monitor_retry{attempts+1}'
    target=root/'runs/queue'/(retry_name+'.json')
    if target.exists():return None
    retry=deepcopy(spec);retry['monitor_original']=original
    # No resource, algorithm, data or quality-gate overrides.
    atomic_json(target,retry)
    state['retries'][original]=attempts+1
    for path in (root/'runs/queue').glob('*.json'):
        if (root/'runs/status'/path.name).exists() or path==target:continue
        queued=read(path)
        if name in queued.get('depends_on',[]):
            queued['depends_on']=[retry_name if d==name else d for d in queued['depends_on']]
            atomic_json(path,queued)
    return retry_name


def enqueue_followups(root,config,statuses):
    added=[]
    for follow in config.get('followups',[]):
        name=follow['id'];path=root/'runs/queue'/(name+'.json')
        if path.exists() or name in statuses:continue
        if not all(statuses.get(dep,{}).get('state')=='succeeded' for dep in follow['spec'].get('depends_on',[])):continue
        if any(read(check['path'],{}).get(check['field'])!=check['equals'] for check in follow.get('report_requirements',[])):continue
        if follow['spec']['kind']!='cpu':raise ValueError('Automatic followups here are CPU preparation only')
        atomic_json(path,follow['spec']);added.append(name)
    return added


def repair_retry_dependencies(root,statuses,replacements):
    """Follow recorded retries even when downstream jobs are published later."""
    repaired=[]
    for path in (root/'runs/queue').glob('*.json'):
        if (root/'runs/status'/path.name).exists():continue
        spec=read(path,{})
        original=spec.get('depends_on',[])
        updated=[]
        for dep in original:
            target=dep;seen=set()
            while statuses.get(target,{}).get('state')=='failed' and target in replacements:
                candidate=replacements[target]
                if candidate in seen or candidate==path.stem:break
                if not (root/'runs/queue'/(candidate+'.json')).exists():break
                seen.add(target);target=candidate
            updated.append(target)
        if updated!=original:
            spec['depends_on']=updated
            spec.setdefault('monitor_dependency_repairs',[]).append(dict(
                timestamp=time.time(),previous=original,replacements=updated,
                reason='Recorded retry existed before dynamic downstream submission'))
            atomic_json(path,spec)
            repaired.append(dict(job=path.stem,previous=original,replacements=updated))
    return repaired


def enqueue_annotation_inbox(root, config):
    """Only a fixed validator handles new annotation DATA; never execute it."""
    inbox=config.get('annotation_inbox')
    if not inbox:return []
    files=sorted(Path(inbox).glob('*.json'))
    if not files:return []
    fingerprint=hashlib.sha256()
    for path in files:
        fingerprint.update(path.name.encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):fingerprint.update(chunk)
    suffix=fingerprint.hexdigest()[:16]
    name='94_accept_region_annotations_'+suffix
    path=root/'runs/queue'/(name+'.json')
    if path.exists():return []
    atomic_json(path,dict(kind='cpu',min_free_gib=100,
        argv=[config['python'],'-u',str(CODE/'accept_region_annotations.py')]))
    publish='95_publish_annotation_readiness_'+suffix
    atomic_json(root/'runs/queue'/(publish+'.json'),dict(kind='cpu',min_free_gib=100,
        depends_on=[name],argv=[config['python'],'-u',str(CODE/'publish_monitor_followup.py')]))
    return [name,publish]


class Monitor:
    def __init__(self,root,config,manage_processes=True):
        self.root=root;self.config=config;self.manage_processes=manage_processes
        self.state_path=root/'runs/monitor_state.json'
        self.state=read(self.state_path,{})

    def emit(self,key,kind,message,detail=None):
        value=dict(kind=kind,message=message,detail=detail)
        signature=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
        if self.state.setdefault('event_signatures',{}).get(key)==signature:return
        self.state['event_signatures'][key]=signature
        event=dict(timestamp=time.time(),key=key,**value)
        with (self.root/'runs/monitor_events.jsonl').open('a') as stream:
            stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        print(json.dumps(event,ensure_ascii=False),flush=True)

    def manager(self,label,script,pid,argv,statuses,findings,now):
        if process_matches(pid,script):return pid
        if label=='runtime':
            orphans=[name for name,s in statuses.items() if s['state']=='running' and
                     process_matches(s.get('pid'),job_entrypoint(s))]
            if orphans:
                findings.append(dict(key='runtime_orphans',message='调度器退出但任务仍在运行；保留进程，暂缓重启避免并发失控',jobs=orphans));return pid
        if not self.manage_processes:return pid
        if now-self.state.setdefault('manager_restart_at',{}).get(label,0)<300:return pid
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        with (self.root/'runs'/f'{label}_managed.log').open('ab') as log:
            process=subprocess.Popen(argv,cwd='/storage/zjs',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.state['manager_restart_at'][label]=now
        self.emit('restart_'+label,'repair','重新启动本项目后台进程',dict(component=label,pid=process.pid))
        return process.pid

    def tick(self):
        now=time.time();root=self.root;findings=[]
        statuses={p.stem:read(p) for p in (root/'runs/status').glob('*.json')}
        statuses={k:v for k,v in statuses.items() if v}
        # Historical failures are kept in logs, not re-announced/retried on install.
        if 'job_states' not in self.state:self.state['job_states']={n:s['state'] for n,s in statuses.items()}
        previous=self.state['job_states']
        resource=read(root/'runs/resource_status.json',{})
        python=self.config['python']
        runtime_pid=self.manager('runtime',CODE/'runtime.py',resource.get('supervisor_pid') or self.state.get('runtime_pid'),
            [python,'-u',str(CODE/'runtime.py'),'--max-gpus','6','--cpu-jobs','4'],statuses,findings,now)
        self.state['runtime_pid']=runtime_pid
        status_pid=self.state.get('status_pid') or self.config.get('status_initial_pid')
        self.state['status_pid']=self.manager('status',CODE/'status.py',status_pid,
            [python,'-u',str(CODE/'status.py'),'--watch'],statuses,findings,now)
        for name,s in statuses.items():
            old=previous.get(name)
            if s['state']=='failed' and old!='failed':
                self.emit('job_'+name,'failure','任务失败，保留原日志及状态',dict(job=name,returncode=s.get('returncode')))
            if s['state']=='failed':
                spec=read(root/'runs/queue'/(name+'.json'),{})
                # Retry only failures first observed during this monitor's lifetime.
                eligible=self.state.setdefault('observed_failures',[])
                if old!='failed' and name not in eligible:eligible.append(name)
                if name in eligible and name not in self.state.setdefault('retried_jobs',{}):
                    retry=retry_job(root,name,spec,s,self.state,now)
                    if retry:
                        self.state['retried_jobs'][name]=retry
                        self.emit('retry_'+name,'repair','已提交限次断点重试',dict(job=name,retry=retry))
                if name in eligible and name not in self.state['retried_jobs']:
                    findings.append(dict(key='failed_'+name,message='任务失败，当前不符合自动重试规则或重试次数已用尽',job=name))
            if s['state']=='succeeded' and old!='succeeded':
                self.emit('job_'+name,'completion','任务完成',dict(job=name))
            if s['state']=='running':
                script=job_entrypoint(s)
                if not process_matches(s.get('pid'),script):
                    findings.append(dict(key='missing_'+name,message='任务进程已退出但退出码尚未确认',job=name))
                log=root/'runs/logs'/(name+'.log');stamp=log.stat().st_mtime if log.exists() else s['started_at']
                spec=read(root/'runs/queue'/(name+'.json'),{})
                for pattern in spec.get('monitor_progress_paths',[]):
                    for p in root.glob(pattern):stamp=max(stamp,p.stat().st_mtime)
                limit=spec.get('monitor_stall_seconds',3600)
                if now-max(stamp,s['started_at'])>limit:
                    findings.append(dict(key='stall_'+name,message='超过进度观察阈值；保留进程，需检查而非盲目终止',job=name,threshold_seconds=limit))
            previous[name]=s['state']
        for repair in repair_retry_dependencies(root,statuses,self.state.get('retried_jobs',{})):
            self.emit('dependency_retry_'+repair['job'],'repair','后续任务依赖已跟随已记录的重试作业',repair)
        for name in enqueue_followups(root,self.config,statuses):
            self.emit('followup_'+name,'progress','已衔接授权范围内的CPU后续任务',dict(job=name))
        for name in enqueue_annotation_inbox(root,self.config):
            self.emit('followup_'+name,'progress','发现新标注文件，已排队校验及状态汇总；未自动通过质量门',dict(job=name))
        active=[n for n,s in statuses.items() if s['state']=='running']
        pending=[p.stem for p in (root/'runs/queue').glob('*.json') if p.stem not in statuses]
        for name in pending:
            spec=read(root/'runs/queue'/(name+'.json'),{})
            failed=[dep for dep in spec.get('depends_on',[]) if statuses.get(dep,{}).get('state') in ['failed','orphaned']]
            if failed:findings.append(dict(key='dependency_'+name,message='等待失败的依赖任务',job=name,dependencies=failed))
        owned={g for s in statuses.values() if s['state']=='running' for g in s.get('gpu_uuids',[])}
        if len(owned)>6:findings.append(dict(key='gpu_limit',message='本项目GPU计数超过6；需检查调度状态',owned_count=len(owned)))
        reserve_gib=disk_reserve_gib()
        if resource.get('disk_free_gib',1000)<reserve_gib:findings.append(dict(key='disk_reserve',message=f'磁盘低于{reserve_gib:g}GiB调度保留线，禁止自动删除源数据'))
        if now-resource.get('timestamp',now)>120 and process_matches(runtime_pid,CODE/'runtime.py'):
            findings.append(dict(key='runtime_heartbeat',message='调度器心跳超过120秒未更新，可能被基础设施调用阻塞'))
        protocol=read(CODE/'protocol.json',{});gates=protocol.get('quality_gates',{})
        if not active and not pending:
            missing=[k for k,v in gates.items() if not v]
            if missing:findings.append(dict(key='scientific_gates',message='预设准备任务已结束；尚未满足质量门：'+', '.join(missing)+'。标注到位后校验，不代填真值。',gates=missing))
        current_keys={f['key'] for f in findings}
        for item in findings:
            if item['key'] not in self.state.get('active_findings',[]):
                self.state.setdefault('event_signatures',{}).pop(item['key'],None)
                self.state['event_signatures'].pop('resolved_'+item['key'],None)
            self.emit(item['key'],'attention',item['message'],{k:v for k,v in item.items() if k not in ['key','message']})
        for key in set(self.state.get('active_findings',[]))-current_keys:
            self.emit('resolved_'+key,'resolved','监控项已恢复或进入下一阶段',dict(finding=key))
        self.state['active_findings']=sorted(current_keys)
        snapshot=dict(timestamp=now,state='monitoring',pid=os.getpid(),interval_seconds=self.config.get('interval_seconds',60),
            active=active,pending=pending,owned_gpu_count=len(owned),findings=findings,runtime_pid=runtime_pid,
            status_pid=self.state.get('status_pid'),automatic_chat_wakeup_available=False,
            recovery_scope='registered CPU followups and at most two explicit resumable transient retries; no arbitrary code edits',
            scientific_gates_unchanged=True,external_notifications_sent=False)
        atomic_json(root/'reports/monitor_status.json',snapshot);atomic_json(self.state_path,self.state)
        lines=['# 持续监控','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
            f'监控PID {os.getpid()}，每{snapshot["interval_seconds"]}秒检查；当前GPU占用 {len(owned)}/6。',
            f'运行中：{active}；排队：{pending}。','',
            '后台规则可修复管理进程退出、限次重试显式允许的临时失败并衔接预设CPU任务。算法修改、独立区域真值和质量门不由守护进程代填。',
            '新增人工标注JSON可放入annotations/inbox，由固定CPU验收程序校验，再更新就绪报告；不会直接启动训练。',
            '当前环境未提供聊天自动唤醒接口；提醒保存在此页和monitor_events.jsonl，不代表会自动发送聊天通知。','']
        lines+=['- '+f['message'] for f in findings] or ['当前无需要处理的监控项。']
        (root/'MONITOR.md').write_text('\n'.join(lines)+'\n')
        return snapshot


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    config=read(CODE/'monitor_config.json');assert config
    lock=(ROOT/'runs/monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    monitor=Monitor(ROOT,config);stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while True:
        monitor.tick()
        if not args.watch or stopping:break
        for _ in range(config.get('interval_seconds',60)):
            if stopping:break
            time.sleep(1)


if __name__=='__main__':main()
