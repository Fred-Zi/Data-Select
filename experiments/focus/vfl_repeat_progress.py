"""CPU-only persistent progress page for the original-method VFL repeat."""
import argparse
import json
import os
from pathlib import Path
import time

from runtime import atomic_json

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101')
RUNS = Path('/storage/zjs/res/selection_v2/runs')


def publish():
    states = {}
    for p in sorted((RUNS/'status').glob('4*_vfl_original*.json')):
        d = json.loads(p.read_text())
        states[p.stem] = {k: d.get(k) for k in ['state', 'gpu_indices', 'pid', 'returncode']}
    counts = {s: len(list((ROOT/s/'rows').glob('*.json'))) for s in ['historical', 'dev', 'test']}
    result = ROOT/'results.md'
    done = states.get('460_vfl_original_report', {}).get('state') == 'succeeded' and result.exists()
    failed = [n for n, d in states.items() if d['state'] == 'failed' and 'watch' not in n]
    progress = dict(state='completed' if done else 'failed' if failed else 'running',
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'), directions=counts,
        expected=dict(historical=15, dev=192, test=192), jobs=states, failures=failed,
        result=str(result) if done else None, method='original local flip_rate; all36 layers;3-layer smoothing')
    atomic_json(ROOT/'progress.json', progress)
    lines = ['# 原VFL方法重做进度', '', progress['timestamp'], '',
        '全36层扫描，以原局部flip_rate的均值曲线经3层平滑后取峰值；不固定L18。', '',
        '| 阶段 | 已完成扫描方向 | 总数 |', '|---|---:|---:|',
        *[f'| {s} | {counts[s]} | {progress["expected"][s]} |' for s in counts], '',
        'GPU扫描、自替换检查由GPU队列执行；渲染、dev冻结、汇总及绘图由CPU队列执行。',
        'dev全量完成后自动冻结候选层，再启动新test扫描；全部完成后自动生成结果与图片。', '',
        f'[实验方案]({ROOT}/execution_plan.md)', f'[冻结协议]({ROOT}/protocol.json)']
    if done:
        lines += ['', f'[完整结果与曲线图]({result})']
    if failed:
        lines += ['', '任务失败：'+', '.join(failed)+'；未将缺失样本当作完成。']
    (ROOT/'progress.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(state=progress['state'], directions=counts, failures=failed)), flush=True)
    return done or bool(failed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--watch', action='store_true')
    args = ap.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Progress task must not claim a GPU'
    while True:
        finished = publish()
        if finished or not args.watch:
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
