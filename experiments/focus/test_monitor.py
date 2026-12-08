"""Recovery policy tests in isolated temporary queues, without real GPUs/jobs."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from monitor import Monitor,enqueue_followups,retry_job,enqueue_annotation_inbox,repair_retry_dependencies
from runtime import atomic_json


class MonitorRecovery(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for p in ['runs/queue','runs/status','runs/logs','reports']:(self.root/p).mkdir(parents=True)
        self.config=dict(python='/usr/bin/python3',followups=[])

    def spec(self,kind='cpu'):
        return dict(kind=kind,gpus=2,argv=['python','-u','/source/audit.py'],requires_gates=['global_split_frozen'],
            monitor_recovery=dict(idempotent_resume=True,retry_limit=2,backoff_seconds=0,
                                  transient_patterns=['database is locked','ReadTimeout']))

    def failure(self,name,log='database is locked'):
        atomic_json(self.root/'runs/status'/(name+'.json'),dict(id=name,state='failed',finished_at=time.time()-10,returncode=1))
        (self.root/'runs/logs'/(name+'.log')).write_text(log)

    def test_fast_failure_gets_one_retry_without_weakening_gpu_or_gates(self):
        monitor=Monitor(self.root,self.config,manage_processes=False);monitor.tick()
        spec=self.spec('gpu');original=deepcopy(spec)
        atomic_json(self.root/'runs/queue/first.json',spec)
        atomic_json(self.root/'runs/queue/next.json',dict(kind='cpu',argv=['next'],depends_on=['first']))
        self.failure('first');monitor.tick();monitor.tick()
        retry=json.loads((self.root/'runs/queue/first_monitor_retry1.json').read_text())
        self.assertEqual(retry['gpus'],2);self.assertEqual(retry['requires_gates'],['global_split_frozen'])
        self.assertEqual(retry['argv'],original['argv'])
        self.assertEqual(json.loads((self.root/'runs/queue/first.json').read_text()),original)
        self.assertEqual(json.loads((self.root/'runs/queue/next.json').read_text())['depends_on'],['first_monitor_retry1'])
        self.assertFalse((self.root/'runs/queue/first_monitor_retry2.json').exists())

    def test_oom_is_not_blindly_retried(self):
        self.failure('job','ReadTimeout\nCUDA out of memory')
        status=json.loads((self.root/'runs/status/job.json').read_text())
        self.assertIsNone(retry_job(self.root,'job',self.spec(),status,{},time.time()))

    def test_dynamic_job_created_after_retry_follows_actual_retry(self):
        atomic_json(self.root/'runs/queue/source_monitor_retry1.json',self.spec())
        spec=dict(kind='cpu',argv=['verify'],depends_on=['source'])
        atomic_json(self.root/'runs/queue/late_verify.json',spec)
        statuses={'source':dict(state='failed'),'source_monitor_retry1':dict(state='succeeded')}
        repairs=repair_retry_dependencies(self.root,statuses,{'source':'source_monitor_retry1'})
        self.assertEqual(len(repairs),1)
        fixed=json.loads((self.root/'runs/queue/late_verify.json').read_text())
        self.assertEqual(fixed['depends_on'],['source_monitor_retry1'])
        self.assertEqual(fixed['argv'],spec['argv'])
        self.assertEqual(repair_retry_dependencies(self.root,statuses,{'source':'source_monitor_retry1'}),[])

    def test_dependency_repair_preserves_running_jobs_and_requires_recorded_queue(self):
        spec=dict(kind='gpu',gpus=1,depends_on=['source'],argv=['train'])
        atomic_json(self.root/'runs/queue/running.json',spec)
        atomic_json(self.root/'runs/status/running.json',dict(state='running'))
        atomic_json(self.root/'runs/queue/pending.json',spec)
        statuses={'source':dict(state='failed')}
        self.assertEqual(repair_retry_dependencies(self.root,statuses,{'source':'absent_retry'}),[])
        atomic_json(self.root/'runs/queue/actual_retry.json',self.spec())
        repair_retry_dependencies(self.root,statuses,{'source':'actual_retry'})
        self.assertEqual(json.loads((self.root/'runs/queue/running.json').read_text()),spec)
        self.assertEqual(json.loads((self.root/'runs/queue/pending.json').read_text())['depends_on'],['actual_retry'])

    def test_fast_completion_is_recorded_once(self):
        monitor=Monitor(self.root,self.config,manage_processes=False);monitor.tick()
        atomic_json(self.root/'runs/status/quick.json',dict(id='quick',state='succeeded'))
        monitor.tick();monitor.tick()
        events=[json.loads(line) for line in (self.root/'runs/monitor_events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['kind']=='completion' and e['detail']['job']=='quick' for e in events),1)

    def test_retry_budget_is_bounded(self):
        self.failure('job');status=json.loads((self.root/'runs/status/job.json').read_text())
        state=dict(retries={'job':2})
        self.assertIsNone(retry_job(self.root,'job',self.spec(),status,state,time.time()))
        self.assertFalse(list((self.root/'runs/queue').iterdir()))

    def test_historical_failure_is_not_reannounced_or_retried(self):
        atomic_json(self.root/'runs/queue/old.json',self.spec());self.failure('old')
        monitor=Monitor(self.root,self.config,manage_processes=False);monitor.tick();monitor.tick()
        events=[json.loads(line) for line in (self.root/'runs/monitor_events.jsonl').read_text().splitlines()]
        self.assertFalse(any(e['kind']=='failure' for e in events))
        self.assertFalse((self.root/'runs/queue/old_monitor_retry1.json').exists())

    def test_registered_followup_requires_evidence_and_only_enqueues_once(self):
        report=self.root/'reports/audit.json';atomic_json(report,dict(state='running'))
        config=dict(followups=[dict(id='follow',spec=dict(kind='cpu',argv=['summary'],depends_on=['source']),
            report_requirements=[dict(path=str(report),field='state',equals='completed')])])
        statuses={'source':dict(state='succeeded')}
        self.assertEqual(enqueue_followups(self.root,config,statuses),[])
        atomic_json(report,dict(state='completed'))
        self.assertEqual(enqueue_followups(self.root,config,statuses),['follow'])
        self.assertEqual(enqueue_followups(self.root,config,statuses),[])

    def test_annotation_inbox_only_triggers_fixed_cpu_validator_once(self):
        inbox=self.root/'inbox';inbox.mkdir();config=dict(self.config,annotation_inbox=str(inbox))
        self.assertEqual(enqueue_annotation_inbox(self.root,config),[])
        atomic_json(inbox/'labels.json',dict(annotations=[],argv=['untrusted command']))
        added=enqueue_annotation_inbox(self.root,config)
        self.assertEqual(len(added),2)
        spec=json.loads((self.root/'runs/queue'/(added[0]+'.json')).read_text())
        self.assertEqual(spec['kind'],'cpu');self.assertTrue(spec['argv'][-1].endswith('/accept_region_annotations.py'))
        self.assertNotIn('untrusted command',spec['argv'])
        self.assertEqual(enqueue_annotation_inbox(self.root,config),[])
        atomic_json(inbox/'labels.json',dict(annotations=[dict(id='new')]))
        self.assertEqual(len(enqueue_annotation_inbox(self.root,config)),2)

    def test_stall_alert_is_quiet_when_unchanged(self):
        now=time.time();atomic_json(self.root/'runs/status/slow.json',dict(id='slow',state='running',
            pid=12345,argv=['python','-u','/source/slow.py'],started_at=now-7200,gpu_uuids=[]))
        atomic_json(self.root/'runs/queue/slow.json',dict(kind='cpu',monitor_stall_seconds=60))
        log=self.root/'runs/logs/slow.log';log.write_text('running');os.utime(log,(now-7200,now-7200))
        monitor=Monitor(self.root,self.config,manage_processes=False)
        with patch('monitor.process_matches',return_value=True):
            snapshot=monitor.tick();size=(self.root/'runs/monitor_events.jsonl').stat().st_size;monitor.tick()
        self.assertIn('stall_slow',[f['key'] for f in snapshot['findings']])
        self.assertEqual((self.root/'runs/monitor_events.jsonl').stat().st_size,size)

    def test_orphan_gpu_job_prevents_scheduler_restart(self):
        monitor=Monitor(self.root,self.config);findings=[]
        statuses={'gpu':dict(state='running',pid=42,argv=['python','-u','/source/gpu.py'])}
        with patch('monitor.process_matches',side_effect=lambda pid,script:str(script)=='/source/gpu.py'),patch('monitor.subprocess.Popen') as popen:
            monitor.manager('runtime','/source/runtime.py',13,['python'],statuses,findings,time.time())
        popen.assert_not_called();self.assertEqual(findings[0]['key'],'runtime_orphans')


if __name__=='__main__':unittest.main()
