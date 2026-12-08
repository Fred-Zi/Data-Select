"""Reviewable fixed-200 repair report; no invented human IoU or gate promotion."""
from collections import Counter
import argparse
import html
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image,ImageDraw
from focus import target_area,project_area,layer_focus
from report_examples import panel
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    ROOT=args.root
    same_batch=ROOT.name=='real_audit_200_v2'
    manifest=json.loads((ROOT/'manifest.json').read_text())
    if same_batch:
        old=json.loads((ROOT.parent/'real_audit_200/manifest.json').read_text())
        assert sorted(x['sample_id'] for x in manifest['examples'])==sorted(x['sample_id'] for x in old['examples'])
    rows=[];cards=[];violations=[]
    for sample in sorted(manifest['examples'],key=lambda s:s['id']):
        directory=Path(sample['output']);status=json.loads((directory/'render_status.json').read_text())
        row=dict(id=sample['id'],dataset=sample['dataset'],task=sample.get('source_task',sample['task']),
                 state=status['state'],aligned=bool(status.get('alignment_verified')),
                 pixel_aligned=bool(status.get('pixel_alignment_verified',status.get('alignment_verified'))),
                 provenance=status.get('reference_provenance'),mean_rgb_error=status.get('mean_rgb_error'),
                 cached_assets=status.get('cached_assets',0),focus=None)
        reason=status.get('failure_reason')
        if not sample.get('input'):reason='text_only_no_input_image'
        reference=directory/'reference.json'
        if reference.exists():
            ref=json.loads(reference.read_text());code=ref['code']
            if row['task']=='web_edit' and ref['provenance']!='input_code':violations.append(sample['id']+':edit_target_leak')
            if not row['aligned'] and not reason:
                reason=('scripted_document_contract_unverified' if re.search(r'<script\b',code,re.I) else
                        'reference_mismatch_or_unresolved_assets' if re.search(r'(?:src|href)=[\"\'](?:https?://|rick\.)',code,re.I) else
                        'reference_does_not_reproduce_input')
        if status['state']=='render_failed':
            errors=' '.join(a.get('error','') for a in status.get('attempts',[]))
            reason=('invalid_source_python' if 'IndentationError' in errors or 'SyntaxError' in errors else
                    'renderer_infrastructure' if 'Protocol error' in errors else 'unsupported_source_or_render')
        panels=[]
        if sample.get('input'):
            source=Image.open(sample['input']).convert('RGB');boxes=source.copy();overlay=source.copy()
            panels.append(panel(source,'Original input'))
            if (directory/'render.png').exists():panels.append(panel(Image.open(directory/'render.png'),'Reference render'))
            else:panels.append(panel(Image.new('RGB',(320,260),'#eee'),'Reference unavailable'))
            if row['aligned']:
                nodes=json.loads((directory/'elements.json').read_text())
                rel=np.asarray(Image.open(directory/'relevance.png'),dtype=float)/255
                if rel.shape!=(source.height,source.width):violations.append(sample['id']+':mask_shape')
                draw=ImageDraw.Draw(boxes)
                for node in nodes:
                    bbox=node.get('bbox')
                    if node['visible']:
                        if not bbox or not node.get('visible_pixels',0):violations.append(sample['id']+':empty_visible')
                        else:
                            if not (0<=bbox[0]<bbox[2]<=source.width and 0<=bbox[1]<bbox[3]<=source.height):
                                violations.append(sample['id']+':out_of_bounds_box')
                            draw.rectangle(bbox,outline='#00a070',width=2)
                    elif node.get('visible_pixels',0):violations.append(sample['id']+':hidden_paints')
                panels.append(panel(boxes,'Verified visible boxes'))
                panels.append(panel(Image.fromarray((rel*255).astype('uint8')),'Visible pixel relevance'))
                colors=np.asarray(source).copy();colors[rel>0]=(colors[rel>0]*.6+np.array([0,220,120])*.4).astype('uint8')
                panels.append(panel(Image.fromarray(colors),'Visible mask on input'))
                target=target_area(rel)
                row['visible_fraction']=float((rel>0).mean())
                row['scoring_eligible']=target is not None
                if target is None:reason='uninformative_visible_relevance'
                attpath=directory/'attention.npz'
                if attpath.exists():
                    a=np.load(attpath);attention=a['attention'];grid=tuple(a['grid'])
                    if target is not None:
                        values=layer_focus(attention,project_area(np.ones_like(rel),grid),project_area(target,grid))
                        if values is not None:row['focus']=dict(all=float(values.mean()),mid=float(values[12:25].mean()))
                    from matplotlib import colormaps
                    field=attention[12:25].mean(axis=0).reshape(grid)
                    normalized=(field-field.min())/(field.max()-field.min()+1e-12)
                    heat=Image.fromarray((colormaps['magma'](normalized)[...,:3]*255).astype('uint8')).resize(source.size,Image.Resampling.NEAREST)
                    panels.append(panel(heat,'Mid attention (display only)'))
            else:row['scoring_eligible']=False
        else:row['scoring_eligible']=False
        while len(panels)<6:panels.append(panel(Image.new('RGB',(320,260),'#eee'),'Unavailable: '+(reason or 'attention pending')[:35]))
        sheet=Image.new('RGB',(1920,290),'white')
        for index,p in enumerate(panels[:6]):sheet.paste(p,(index*320,0))
        sheet.save(directory/'review.jpg',quality=86)
        row['reason']=reason;rows.append(row)
        group='supported' if row['scoring_eligible'] else 'unsupported'
        cards.append(f'<article data-group="{group}" data-dataset="{row["dataset"]}"><h2>{html.escape(row["id"])}</h2>'
                     f'<img loading="lazy" src="{row["id"]}/review.jpg"><pre>{html.escape(json.dumps(row,ensure_ascii=False))}</pre></article>')
    before=json.loads((ROOT.parent/'real_audit_200/rendering_report.json').read_text())['results'] if same_batch else None
    report=dict(state='repairs_reviewable_quality_gate_pending',same_200_ids=same_batch,total=len(rows),
                manifest=str(ROOT/'manifest.json'),
                before=(dict(aligned=sum(v.get('alignment_verified',False) for v in before.values()),
                            render_failed=sum(v['state']=='render_failed' for v in before.values())) if before else None),
                after=dict(aligned=sum(r['aligned'] for r in rows),render_failed=sum(r['state']=='render_failed' for r in rows),
                           pixel_aligned=sum(r['pixel_aligned'] for r in rows),
                           scoring_eligible=sum(r['scoring_eligible'] for r in rows),
                           scored_diagnostics=sum(r['focus'] is not None for r in rows),
                           input_code_verified=sum(r['aligned'] and r['provenance']=='input_code' for r in rows)),
                reasons=dict(Counter(r['reason'] for r in rows if r['reason'])),
                per_stratum={f'{d}/{t}':dict(total=sum(r['dataset']==d and r['task']==t for r in rows),
                             aligned=sum(r['dataset']==d and r['task']==t and r['aligned'] for r in rows))
                             for d,t in sorted({(r['dataset'],r['task']) for r in rows})},
                invariant_violations=violations,input_alignment_threshold_unchanged=.01,
                real_visibility_iou=None,human_region_annotation_complete=False,results=rows)
    atomic_json(ROOT/'repair_report.json',report)
    report_name='visibility_repair.json' if same_batch else ROOT.name+'_review.json'
    atomic_json(ROOT.parent.parent/'reports'/report_name,report)
    (ROOT/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Fixed 200 visibility repair audit</title>
    <style>body{font:15px system-ui;margin:24px;background:#fafafa}article{padding:16px;background:white;margin:16px 0}img{width:100%;max-width:1920px}pre{white-space:pre-wrap}button{padding:10px;margin:4px}</style>
    <h1>Visibility region audit</h1><p>Overlays appear only after input alignment verification. Unsupported and text-only rows retain NA, never focus=0. Human region IoU is pending; this page does not pass the training gate.</p>
    <button onclick="filter('all')">All</button><button onclick="filter('supported')">Scorable</button><button onclick="filter('unsupported')">Unsupported</button>
    <script>function filter(s){document.querySelectorAll('article').forEach(a=>a.hidden=s!='all'&&a.dataset.group!=s)}</script>'''+''.join(cards))
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False),flush=True)
    if violations:raise ValueError('Visibility invariants failed; review report')


if __name__=='__main__':main()
