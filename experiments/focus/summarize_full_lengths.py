"""Read completed indices; publish length buckets without excluding records."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
from runtime import atomic_json

ROOT=Path('/storage/zjs')
REPORTS=ROOT/'res/selection_v2/reports'


def main():
    audit=json.loads((REPORTS/'full_pool_lengths.json').read_text())
    assert audit['state']=='completed' and audit['counted']==2311082 and audit['unsupported']==0
    bins=[8192,16384,32768,65536,131072,262144,524288,1048576]
    expression='CASE '+''.join(f'WHEN full_tokens<={n} THEN "le_{n}" ' for n in bins)+'ELSE "gt_1048576" END'
    totals=Counter();strata=defaultdict(Counter);long=[];causal=defaultdict(Counter)
    for source in audit['source_summaries']:
        db=sqlite3.connect('file:'+source['index']+'?mode=ro',uri=True)
        for task,bucket,n in db.execute(f'SELECT task,{expression},COUNT(*) FROM lengths GROUP BY task,2'):
            totals[bucket]+=n;strata[source['dataset']+'/'+task][bucket]+=n
        for task,has_image,supported,n in db.execute('SELECT task,image_grid_json!="[]",scal_causal_order_possible,COUNT(*) FROM lengths GROUP BY 1,2,3'):
            causal[source['dataset']+'/'+task]['image_rows' if has_image else 'text_only_rows']+=n
            if has_image:causal[source['dataset']+'/'+task]['causal_query_supported' if supported else 'causal_query_unsupported']+=n
        for key,i,task,prefill,full in db.execute('SELECT record_key,row_index,task,prefill_tokens,full_tokens FROM lengths WHERE full_tokens>32768 ORDER BY full_tokens DESC'):
            long.append(dict(record_key=key,row_index=i,task=task,dataset=source['dataset'],source=source['source'],
                             prefill_tokens=prefill,full_tokens=full,answer_and_end_tokens=full-prefill))
        db.close()
    assert sum(totals.values())==audit['counted'] and len(long)==552
    long.sort(key=lambda r:(-r['full_tokens'],r['record_key']))
    long_path=ROOT/'data/manifests/lengths_v2/over_32768.jsonl'
    long_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in long))
    summary=dict(state='completed_length_summary_policy_not_frozen',total=audit['counted'],bins=dict(totals),
        full_16384=audit['full_16384'],full_32768=audit['full_32768'],over_16384=5272,over_32768=len(long),
        max_full_tokens=audit['max_full_tokens'],per_task={k:dict(v) for k,v in sorted(strata.items())},
        native_scal_causal_coverage={k:dict(v) for k,v in sorted(causal.items())},
        long_record_manifest=str(long_path),long_by_task=dict(Counter(r['dataset']+'/'+r['task'] for r in long)),
        training_protocol_frozen=False,source_records_removed=False,answers_truncated=False,
        candidate_policy='Uniform 32768 cap; over-limit records remain separate pending extended-context feasibility and common eligibility policy',
        full_pool_fraction_denominator_not_frozen=True)
    atomic_json(REPORTS/'full_pool_length_summary.json',summary)
    lines=['# 全量精确长度审计','',f'共 {audit["counted"]:,} 条，182/182 分片完成，解析失败0；未删记录、未截断答案。','',
       '| 完整训练长度 | 条数 |','|---|---:|']
    previous=0
    for upper in bins:
        lines.append(f'| {previous+1:,}–{upper:,} | {totals["le_"+str(upper)]:,} |');previous=upper
    lines += [f'| >1,048,576 | {totals["gt_1048576"]:,} |','',
       f'16K以内 {audit["full_16384"]:,}；32K以内 {audit["full_32768"]:,}。超过32K共552条，最长 {audit["max_full_tokens"]:,}。','',
       '32K已通过本机48GB版4090合成显存校准。统一32K上限为候选策略；超长样本独立保留，尚未冻结最终训练支持范围及比例分母，不能让各选择臂训练时各自跳过。','',
       '## 原生ScalSelect因果支持','', '| 来源/任务 | 有图 | query可看图 | query不可看图 | 无图 |','|---|---:|---:|---:|---:|']
    for key,values in sorted(causal.items()):
        lines.append(f'| {key} | {values["image_rows"]:,} | {values["causal_query_supported"]:,} | {values["causal_query_unsupported"]:,} | {values["text_only_rows"]:,} |')
    lines += ['', '这些是保留原始消息顺序时的token级支持诊断，不是选择效果。不能通过静默移动图像或替换query称为原生ScalSelect。',
              '', '后续仍需：真实区域独立验收、近重复与来源核验、共同长度和支持策略、最终划分。']
    (REPORTS/'full_pool_length_summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['per_task','native_scal_causal_coverage']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
