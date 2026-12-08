"""Low-cost CPU status monitor; records actual controls/rows, never guesses results."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/layers/vfl_fine_20261103')
STATUS=ROOT.parents[1]/'runs/status'
JOBS=['510a_fine_dev_ready','510b_fine_prepare_retry','511_fine_existing_outputs','512_fine_role_metrics',
      '521_fine_dev_0','521_fine_dev_1','531_fine_freeze','541_fine_test_0','541_fine_test_1','551_fine_report']


def snapshot():
    recovery=ROOT/'numeric_recovery.json'
    jobs=list(JOBS)
    historical_failures=[]
    report_job='551_fine_report'
    if recovery.exists():
        plan=json.loads(recovery.read_text())
        jobs=[n for n in jobs if n not in ['541_fine_test_0','551_fine_report']]
        jobs+=['560_fine_numeric_audit']+plan['jobs']
        historical_failures=['541_fine_test_0: original control failure preserved; recovery pending or complete']
        report_job='581_fine_report'
    states={n:json.loads((STATUS/(n+'.json')).read_text()) if (STATUS/(n+'.json')).exists() else {'state':'pending'} for n in jobs}
    counts={split:len(list((ROOT/split/'rows').glob('*.json'))) for split in ['dev','test']}
    controls={p.stem:json.loads(p.read_text())['state'] for p in (ROOT/'controls').glob('*.json')}
    finished=states[report_job]['state']=='succeeded'
    failed=[n for n,s in states.items() if s['state']=='failed']
    value=dict(timestamp=datetime.now().astimezone().isoformat(),state='completed' if finished else 'failed' if failed else 'running',
        counts=counts,expected_directions_per_split=192,controls=controls,failed=failed,historical_failures=historical_failures,
        jobs={n:{k:v for k,v in s.items() if k in ['state','pid','gpu_indices','returncode']} for n,s in states.items()})
    atomic_json(ROOT/'live_progress.json',value)
    lines=['# 细化指标实时进展','',value['timestamp'],'',
        '已有1152输出的细化补算、标题/Note指标：已完成。',
        f"新VFL开发方向：{counts['dev']}/192；独立测试方向：{counts['test']}/192。",
        'GPU校验：'+str(controls),'', '|任务|状态|GPU|','|---|---|---|']
    for n,s in states.items():lines.append(f"|{n}|{s['state']}|{s.get('gpu_indices',[])}|")
    lines+=['','尚无完整测试结果时，不根据部分方向更新候选层或宣布分离。',
        '[指标与已完成结果]('+str(ROOT/'progress_and_metrics.md')+')']
    if historical_failures:lines+=['','原test0数值校验失败记录保留，当前显示独立审计与补跑的状态；未放宽0.01校验阈值。']
    if finished:lines+=['','[新VFL完整测试报告]('+str(ROOT/'results.md')+')']
    (ROOT/'live_progress.md').write_text('\n'.join(lines)+'\n')
    return finished or bool(failed)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    while True:
        ended=snapshot()
        if ended or not args.watch:break
        time.sleep(30)
