"""Trace audit support to original modality and reference render; do not infer data quality from focus support."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
from PIL import Image
from runtime import atomic_json

ROOT=Path('/storage/zjs')
AUDIT=ROOT/'res/selection_v2/visibility/full_pool_audit_200_v3'


def main():
    db=sqlite3.connect('file:'+str(ROOT/'data/manifests/global_v2/exact_groups.sqlite')+'?mode=ro',uri=True)
    population=[dict(dataset=d,task=t,image_count=n,rows=c) for d,t,n,c in db.execute(
        'SELECT dataset,task,image_count,COUNT(*) FROM samples GROUP BY dataset,task,image_count')]
    db.close()
    rows=[];groups=defaultdict(Counter)
    for sample in json.loads((AUDIT/'manifest.json').read_text())['examples']:
        directory=Path(sample['output']);status=json.loads((directory/'render_status.json').read_text())
        task=sample.get('source_task',sample['task'])
        if sample['input_images']==0:reason='text_only_not_a_focus_failure'
        elif sample['input_images']!=1:reason='multi_image_mapping_pending'
        elif status.get('alignment_verified'):reason='supported_pending_independent_region_acceptance'
        elif status['state']=='render_timeout':reason='audit_renderer_timeout_retryable'
        elif status['state']=='render_failed':reason='source_or_renderer_failure_requires_review'
        else:reason=status.get('failure_reason') or 'unclassified_requires_review'
        row=dict(id=sample['id'],dataset=sample['dataset'],task=task,input_images=sample['input_images'],
                 reason=reason,status=status,provenance=status.get('reference_provenance'))
        for name in ['input','render']:
            p=directory/(name+'.png')
            if p.exists():
                with Image.open(p) as im:row[name+'_size']=list(im.size)
        if reason=='reference_does_not_reproduce_input':
            row['mismatch_type']='native_dimensions_differ' if row.get('input_size')!=row.get('render_size') else 'native_pixels_differ'
        rows.append(row);groups[sample['dataset']+'/'+task][reason]+=1
    report=dict(state='completed_diagnosis_not_final_support_freeze',manifest=str(AUDIT/'manifest.json'),population=population,
                total=len(rows),reason_counts=dict(Counter(x['reason'] for x in rows)),per_stratum={k:dict(v) for k,v in sorted(groups.items())},results=rows)
    atomic_json(ROOT/'res/selection_v2/reports/coverage_diagnosis.json',report)
    lines=['# 可评分覆盖率原因核查','',
           '本轮200条是按任务配额抽取的诊断集，48/200不能作为全量支持率估计。33条为原始无图任务，不能作为渲染失败。', '',
           '| 来源/任务 | 原始无图 | 通过输入及可见性合同 | 其余原因 |','|---|---:|---:|---|']
    for k,v in sorted(groups.items()):
        other={a:b for a,b in v.items() if a not in ['text_only_not_a_focus_failure','supported_pending_independent_region_acceptance']}
        lines.append(f'| {k} | {v["text_only_not_a_focus_failure"]} | {v["supported_pending_independent_region_acceptance"]} | {other} |')
    lines+=['','## 查清的Janus情况','',
        '- SVG全量19,992条均无输入图；诊断集10条无图是实际模态，并非SVG渲染器失效。',
        '- demo全量109,820条无图、109,732条有图；本轮有图14条均包含活动脚本。CSP阻止动态绘制，因此暂不支持，不能用静态背景像素接近作为通过。',
        '- python_chart全量181,564条无图、100,001条有图；本轮只有3条有图：1条原始Python缩进错误，2条代码的原生导出尺寸与输入图不一致。',
        '- 原生尺寸不同不通过缩放强制匹配；无输入侧可靠映射时保持NA。',
        '', '## 共同支路规则','',
        '无图、动态脚本未核验、缺资源、输入映射不可信与当前未支持渲染器保留在候选清单；所有Controlled方法使用同一分层随机支路。',
        '超时和基础设施错误先重试并单列，不自动判为坏数据；原始代码不因诊断改写。支持集须在最终评分后统一冻结。',
        '', '## 独立核验限制','',
        '当前审核是实现诊断，不是人工区域真值；真实IoU和95%无明显错位门槛仍待验收。']
    (ROOT/'res/selection_v2/reports/coverage_diagnosis.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['results','population']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
