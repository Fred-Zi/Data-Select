"""Schedule formal dev judging with the unchanged frozen semantic judge."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import time
from pathlib import Path

from vfl_size_common_20261113b import ROOT, RUNS, guard, read, sha, atomic_json, budget
from vfl_priority_20261113 import claim

RECEIPT = ROOT / 'dev_semantic_priority.json'


def ordered_paths():
    pairs = read(ROOT / 'dev_manifest.json')['pairs']
    selected = read(ROOT / 'metric_frozen.json')['metric_layers']
    peaks = read(ROOT / 'dev_frozen.json')['selected']
    priority = []
    for size in ['small', 'medium', 'large']:
        for attr in ['text', 'color', 'position', 'structure']:
            for task in ['chart', 'web']:
                candidates = [p for p in pairs if (p['task'], p['attribute'], p['size']) == (task, attr, size)]
                pair = min(candidates, key=lambda p: hashlib.sha256(('judge-priority/' + p['id']).encode()).hexdigest())
                layer = (selected[task]['text_char_score'] if attr == 'text' else
                         selected[task]['roi_color_score'] if attr == 'color' else
                         selected[task]['clip_fullcanvas'] if attr == 'structure' else peaks[task]['position'])
                for side in ['a', 'b']:
                    for arm in [-1, layer]:
                        priority.append(ROOT / 'dev/generations' / f'L{arm}' / (pair['id'] + '_' + side + '.json'))
    rest = sorted((ROOT / 'dev/generations').glob('*/*.json'))
    assert len(rest) == 2112 and len(set(priority)) == 96
    assert all(p.exists() for p in priority)
    return priority + [p for p in rest if p not in set(priority)], priority


def worker(index):
    guard()
    receipt = read(RECEIPT)
    assert receipt['wrapper_sha256'] == sha(__file__)
    import vfl_size_gpu_20261113b as frozen
    assert read(ROOT / 'judge_calibration.json')['state'] == 'passed'
    paths, _ = ordered_paths()
    pairs = {p['id']: p for p in frozen.manifest('dev')}
    vfl = frozen.SizeVFL()
    for path in paths:
        budget()
        dest = ROOT / 'dev/judge' / path.parent.name / path.name
        if dest.exists():
            continue
        with claim(ROOT / 'priority_locks/dev/judge' / (path.parent.name + '_' + path.stem + '.lock')) as owned:
            if not owned or dest.exists():
                continue
            row = read(path)
            assert row['protocol_sha256'] == sha(ROOT / 'protocol.json')
            pair = pairs[row['pair']]
            result = dict(pair=row['pair'], recipient=row['recipient'], layer=row['layer'], calibration_state='passed')
            for side in ['a', 'b']:
                result[side] = frozen.ask(vfl, pair['task'], pair['attribute'],
                                          Path(pair[side]['code']).read_text(), row['text'], path.stem + '/' + side)
            atomic_json(dest, result)
            atomic_json(ROOT / 'progress' / f'dev_semantic_{index}.json',
                        dict(last=str(dest), timestamp=time.time(), protocol_sha256=sha(ROOT / 'protocol.json')))
            print('judged formal dev', path.parent.name, path.stem, flush=True)
            summary()


def summary():
    guard()
    paths, priority = ordered_paths()
    groups = defaultdict(Counter)
    pending = []
    details = []
    for path in paths:
        dest = ROOT / 'dev/judge' / path.parent.name / path.name
        if not dest.exists():
            pending.append(str(path))
            continue
        row, judged = read(path), read(dest)
        evaluation = read(ROOT / 'dev/evaluations' / path.parent.name / path.name)
        recipient, donor = row['recipient'], row['donor']
        a, b = judged[recipient].get('property_equivalent'), judged[donor].get('property_equivalent')
        category = ('unknown' if a is None or b is None else
                    'both' if a and b else 'donor_only' if b else 'recipient_only' if a else 'neither')
        valid = evaluation['complete_valid_output']
        item = dict(pair=row['pair'], task=row['task'], attribute=row['attribute'], size=row['size'],
                    layer=row['layer'], recipient=recipient, donor=donor, category=category,
                    complete_valid=valid, donor_property_equivalent=b,
                    recipient_property_equivalent=a, judge_path=str(dest),
                    donor_whole_scene_equivalent=judged[donor].get('whole_scene_equivalent'),
                    donor_unrelated_changes=judged[donor].get('unrelated_changes'))
        details.append(item)
        key = (row['task'], row['attribute'], 'baseline' if row['layer'] == -1 else 'patched')
        count = groups[key]
        count['n'] += 1
        count[category] += 1
        count['valid_donor_match'] += int(valid and b is True)
        count['valid_donor_only'] += int(valid and category == 'donor_only')
    batch_done = sum((ROOT / 'dev/judge' / p.parent.name / p.name).exists() for p in priority)
    info = dict(state='completed' if not pending else 'partial', generated_outputs=2112,
                judged_outputs=len(details), priority_batch_expected=96, priority_batch_completed=batch_done,
                timestamp=time.time(), model='Qwen3-VL-8B-Instruct; same unpatched model, code-only auxiliary judge',
                protocol_sha256=sha(ROOT / 'protocol.json'),
                scope='Formal generated outputs, not calibration. Priority batch stratified by task/attribute/size/direction/baseline vs dev-selected arm; no new selection on judge outcomes.',
                groups=[dict(task=k[0], attribute=k[1], arm=k[2], **v) for k, v in sorted(groups.items())],
                details=details)
    atomic_json(ROOT / 'dev_semantic_live.json', info)
    lines = ['# 正式 dev 输出语义裁判结果', '',
             f"状态：{info['state']}；已评 {len(details)}/2112；优先分层批次 {batch_done}/96。", '',
             '相同未干预模型仅阅读代码，辅助判断固定目标属性，不构成独立程序等价证明。',
             'donor-only 指匹配 donor 且不匹配 recipient；both 表示同时判为匹配，不能视为区分目标成功。',
             '完整可渲染条件由已完成的客观评测读取；未知及无效输出保留在分母。', '',
             '| 域 | 属性 | 干预 | 已评 | donor-only | recipient-only | both | neither | unknown | 有效 donor-only |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in info['groups']:
        lines.append('| ' + ' | '.join(str(g.get(k, 0)) for k in
                     ['task', 'attribute', 'arm', 'n', 'donor_only', 'recipient_only', 'both', 'neither', 'unknown', 'valid_donor_only']) + ' |')
    lines += ['', '未评完的分组可能不平衡；中途计数不可用于层优劣或功能分离结论。', '',
              f'[逐输出原始裁判路径及分类]({ROOT}/dev_semantic_live.json)']
    # A worker may finish another output while this snapshot is being collected.
    atomic_json(ROOT / f'progress/dev_semantic_summary_{__import__("os").getpid()}.json',
                dict(judged_outputs=len(details), timestamp=time.time()))
    target = ROOT / 'dev_semantic_live.md'
    temp = target.with_name(target.name + f'.{__import__("os").getpid()}.tmp')
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(target)
    return info


def restore():
    guard()
    info = summary()
    assert info['judged_outputs'] == 2112
    receipt = read(RECEIPT)
    archive = ROOT / 'dev_semantic_pause_archive'
    for name in receipt['paused_test_jobs']:
        path = RUNS / 'status' / (name + '.json')
        assert read(path)['state'] == 'paused_for_dev_semantics'
        path.replace(archive / (name + '_paused_status.json'))
    atomic_json(ROOT / 'dev_semantic_test_resumed.json', dict(timestamp=time.time(), jobs=receipt['paused_test_jobs']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['worker', 'summary', 'restore'])
    parser.add_argument('--worker', type=int, default=0)
    args = parser.parse_args()
    if args.mode == 'worker':
        worker(args.worker)
    elif args.mode == 'summary':
        print(json.dumps({k: v for k, v in summary().items() if k != 'details'}, ensure_ascii=False))
    else:
        restore()
