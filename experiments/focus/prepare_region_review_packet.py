"""Prioritize reviewable examples; never create or certify human annotations."""
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import random
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    path=ROOT/'visibility/full_pool_audit_200_v4'
    manifest=json.loads((path/'manifest.json').read_text())
    review=json.loads((ROOT/'reports/full_pool_audit_200_v4_review.json').read_text())
    samples={s['id']:s for s in manifest['examples']};groups=defaultdict(list)
    for row in review['results']:
        if row['focus'] is not None:groups[(row['dataset'],row['task'])].append(row)
    selected={};reasons=defaultdict(list)
    def add(row,reason):
        selected[row['id']]=row;reasons[row['id']].append(reason)
    for key,rows in sorted(groups.items()):
        for band in ['all','mid']:
            ordered=sorted(rows,key=lambda r:(r['focus'][band],r['id']))
            add(ordered[0],f'{key}: {band} preview-low');add(ordered[-1],f'{key}: {band} preview-high')
    # Review unsupported causes alongside scorable cases, without inventing scores.
    unsupported=defaultdict(list)
    for row in review['results']:
        if not row['scoring_eligible']:unsupported[row['reason']].append(row)
    for reason,rows in sorted(unsupported.items()):
        if len(selected)>=24:break
        add(sorted(rows,key=lambda r:r['id'])[0],'unsupported: '+str(reason))
    rest=[r for r in review['results'] if r['focus'] is not None and r['id'] not in selected]
    random.Random(42).shuffle(rest)
    for row in rest:
        if len(selected)>=24:break
        add(row,'seed42 diagnostic review')
    out=ROOT/'review_packet';out.mkdir(exist_ok=True);entries=[];cards=[]
    for key,row in selected.items():
        sample=samples[key];directory=Path(sample['output']);source=sample.get('input')
        entry=dict(id=key,dataset=row['dataset'],task=row['task'],review_reasons=reasons[key],
            original_image=source,original_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None,
            candidate_mask=str(directory/'relevance.png') if row['scoring_eligible'] else None,
            preview_focus=row['focus'],support_reason=row['reason'],review_image=str(directory/'review.jpg'),
            independent_annotation_required=True,reviewed=False)
        entries.append(entry)
        image='../visibility/full_pool_audit_200_v4/'+key+'/review.jpg'
        cards.append(f'<article><h2>{html.escape(key)}</h2><p>{html.escape("; ".join(reasons[key]))}</p>'
                     f'<img loading="lazy" src="{html.escape(image)}"><pre>{html.escape(json.dumps(entry,ensure_ascii=False))}</pre></article>')
    packet=dict(state='prepared_pending_independent_review',priority_examples=len(entries),real_audit_examples=200,
        scoring_eligible=48,independent_original_annotations_created=0,human_region_iou=None,
        annotation_tool=str(path/'independent_annotation.html'),protocol_gates_changed=False,examples=entries)
    atomic_json(out/'manifest.json',packet)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>区域审核优先清单</title>'
       '<style>body{font:15px system-ui;margin:24px}article{padding:16px;border:1px solid #ddd;margin:20px 0}img{width:100%}pre{white-space:pre-wrap}</style>'
       '<h1>区域审核优先清单</h1><p>预览分数仅用于诊断选例。独立标注请先看原图，提交标注后再揭示候选mask。本页不生成真值、不通过质量门。</p>'
       '<a href="../visibility/full_pool_audit_200_v4/independent_annotation.html">打开独立原图标注工具</a>'+''.join(cards))
    atomic_json(ROOT/'reports/region_review_packet.json',{k:v for k,v in packet.items() if k!='examples'})
    print('Prepared',len(entries),'priority examples; human IoU remains pending',flush=True)


if __name__=='__main__':main()
