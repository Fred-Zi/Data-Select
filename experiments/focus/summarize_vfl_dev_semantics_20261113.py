"""Snapshot the predefined, outcome-independent first96 formal dev judgments."""
from collections import defaultdict, Counter
from pathlib import Path
import time
from vfl_dev_judge_priority_20261113 import ordered_paths
from vfl_size_common_20261113b import ROOT, read, atomic_json, sha, guard


def report():
    guard()
    _, paths = ordered_paths()
    rows = []
    for path in paths:
        p = ROOT / 'dev/judge' / path.parent.name / path.name
        if not p.exists():
            continue
        g, j = read(path), read(p)
        e = read(ROOT / 'dev/evaluations' / path.parent.name / path.name)
        d, r = j[g['donor']], j[g['recipient']]
        valid = e['complete_valid_output']
        rows.append(dict(pair=g['pair'], task=g['task'], attribute=g['attribute'], size=g['size'],
                         recipient=g['recipient'], donor=g['donor'], layer=g['layer'], complete_valid=valid,
                         donor_match=d.get('property_equivalent'), recipient_match=r.get('property_equivalent'),
                         donor_only=bool(valid and d.get('property_equivalent') is True and r.get('property_equivalent') is False),
                         donor_score=int(valid and d.get('property_equivalent') is True)-int(valid and r.get('property_equivalent') is True),
                         donor_reason=d.get('reason', d.get('raw', '')), recipient_reason=r.get('reason', r.get('raw', '')),
                         donor_whole_equivalent=d.get('whole_scene_equivalent'), donor_unrelated_changes=d.get('unrelated_changes'),
                         objective_donor=e[g['donor']], objective_recipient=e[g['recipient']], judge_path=str(p)))
    groups = []
    matched = []
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[row['pair'], row['recipient']]['baseline' if row['layer'] < 0 else 'patched'] = row
    for (pair, side), arms in by_pair.items():
        if len(arms) != 2:
            continue
        a, b = arms['baseline'], arms['patched']
        metric = {'text': 'text_char_score', 'color': 'roi_color_score', 'position': 'roi_pixel_score', 'structure': 'clip_fullcanvas'}[a['attribute']]
        visual_gain = ((b['objective_donor'][metric]-b['objective_recipient'][metric])-
                       (a['objective_donor'][metric]-a['objective_recipient'][metric]))
        matched.append(dict(pair=pair, recipient=side, task=a['task'], attribute=a['attribute'], size=a['size'],
                            layer=b['layer'], semantic_directional_gain=b['donor_score']-a['donor_score'],
                            rendered_metric=metric, rendered_directional_gain=visual_gain))
    for task in ['chart', 'web']:
        for attr in ['text', 'color', 'position', 'structure']:
            group = dict(task=task, attribute=attr)
            for arm in ['baseline', 'patched']:
                rr = [r for r in rows if r['task']==task and r['attribute']==attr and (r['layer'] < 0)==(arm=='baseline')]
                group[arm] = dict(n=len(rr), valid=sum(r['complete_valid'] for r in rr),
                                  donor_only=sum(r['donor_only'] for r in rr),
                                  both=sum(r['donor_match'] is True and r['recipient_match'] is True for r in rr),
                                  neither=sum(r['donor_match'] is False and r['recipient_match'] is False for r in rr),
                                  unknown=sum(r['donor_match'] is None or r['recipient_match'] is None for r in rr))
            mm = [r for r in matched if r['task']==task and r['attribute']==attr]
            group['paired_n']=len(mm)
            group['semantic_directional_gain']=sum(r['semantic_directional_gain'] for r in mm)/len(mm) if mm else None
            group['rendered_directional_gain']=sum(r['rendered_directional_gain'] for r in mm)/len(mm) if mm else None
            groups.append(group)
    result = dict(state='completed_cohort' if len(rows)==96 else 'partial_cohort', cohort_expected=96,
                  judged_outputs=len(rows), full_dev_expected=2112,
                  full_dev_judged=sum(1 for _ in (ROOT/'dev/judge').glob('*/*.json')),
                  timestamp=time.time(), protocol_sha256=sha(ROOT/'protocol.json'), groups=groups,
                  matched_effects=matched, rows=rows,
                  limitations=['Outcome-independent stratified priority cohort, not full dev or independent test.',
                               'Same-model code-only auxiliary judge; not formal semantic equivalence.',
                               'Property judgments can conflate unrelated layout/style changes; examples require caution.',
                               'Unknown judgments and invalid renders retained; no new visual success threshold or joint acceptance rule.'])
    atomic_json(ROOT/'dev_semantic_priority96.json',result)
    lines=['# 正式生成输出语义裁判：优先分层批次', '',
           f"本批已评 {len(rows)}/96；全 dev 已评 {result['full_dev_judged']}/2112。", '',
           '本批在看裁判结果前，按两域×四属性×三尺寸×双方向×baseline/候选层确定。每个域/属性应有 baseline6、干预6，共12个正式输出。不是校准数据，也不是独立test结果。', '',
           '目标达成（严格辅助口径）：生成完整且可渲染，裁判认为匹配donor属性且不匹配recipient属性。分母包含无效输出、未知判断。', '',
           '| 域 | 属性 | baseline目标匹配 | 干预目标匹配 | 配对数 | 语义方向增益 | 渲染方向增益 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for g in groups:
        a,b=g['baseline'],g['patched']
        sg='—' if g['semantic_directional_gain'] is None else f"{g['semantic_directional_gain']:+.4f}"
        vg='—' if g['rendered_directional_gain'] is None else f"{g['rendered_directional_gain']:+.6f}"
        lines.append(f"| {g['task']} | {g['attribute']} | {a['donor_only']}/{a['n']} | {b['donor_only']}/{b['n']} | {g['paired_n']} | {sg} | {vg} |")
    lines+=['', '语义方向增益为 donor匹配−recipient匹配，相对baseline的变化；未知判断不算匹配。渲染方向增益分别使用文字字符分数、ROI颜色、ROI像素、全图CLIP。不同指标不可横向比较绝对大小。', '',
            '裁判只看代码，不接收截图；与被测模型同源。已发现目标属性相同但因为布局不同被判属性不等价的例子，所以表中匹配数是模型辅助读出，不是可靠的人工真值成功率。', '',
            '完整场景等价与无关改动分别留档，尚未设定视觉误差阈值或联合成功判据。此小批次不能用于宣称功能分层或替代完整dev/test统计。', '',
            f'[逐输出代码路径、理由及渲染得分]({ROOT}/dev_semantic_priority96.json)', '',
            '## 正式输出示例与原始理由', '']
    examples=[]
    for row in rows:
        if row['layer']<0:continue
        if row['donor_only'] or len(examples)<2:examples.append(row)
        if len(examples)>=4:break
    for x in examples:
        lines += [f"### {x['pair']} / recipient {x['recipient']} / L{x['layer']}", '',
                  f"完整可渲染：{x['complete_valid']}；donor属性匹配：{x['donor_match']}；recipient属性匹配：{x['recipient_match']}。", '',
                  'donor比较理由：'+x['donor_reason'], '', 'recipient比较理由：'+x['recipient_reason'], '',
                  f"[原始裁判记录]({x['judge_path']})", '']
    p=ROOT/'dev_semantic_priority96.md';p.write_text('\n'.join(lines)+'\n')
    print({k:v for k,v in result.items() if k not in ['rows','matched_effects']})


if __name__=='__main__':report()
