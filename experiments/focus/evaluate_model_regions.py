"""Compare previously committed original-only masks with candidate visibility.
Foreground evidence overlap is diagnostic: never label it human region IoU.
"""
from pathlib import Path
import json,hashlib,html
from collections import defaultdict
import numpy as np
from scipy.ndimage import binary_dilation
from PIL import Image,ImageOps,ImageDraw
from runtime import atomic_json
R=Path('/storage/zjs/res/selection_v2');O=R/'visibility/independent_model_review_v1'

def main():
 annotations=O/'annotations.json';a=json.loads(annotations.read_text())
 samples={s['id']:s for s in json.loads((R/'visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples']}
 rows=[];cards=[]
 for x in a['annotations']:
  assert hashlib.sha256(Path(x['original']).read_bytes()).hexdigest()==x['original_sha256']
  s=samples[x['id']];candidate=Path(s['output'])/'relevance.png';p=np.array(Image.open(candidate).convert('L'))>0
  g=np.array(Image.open(x['mask']).convert('L'))>0;unknown=np.array(Image.open(x['uncertain']).convert('L'))>0
  assert p.shape==g.shape==(x['height'],x['width']);valid=~unknown
  row={k:x[k] for k in ['id','dataset','task','diagnostic_mask_available','note']}
  if x['diagnostic_mask_available']:
   inter=int((p&g&valid).sum());union=int(((p|g)&valid).sum());pred=int((p&valid).sum());gt=int((g&valid).sum())
   row.update(foreground_evidence_iou=inter/union if union else None,foreground_precision=inter/pred if pred else None,foreground_recall=inter/gt if gt else None,intersection=inter,union=union,candidate_pixels=pred,foreground_pixels=gt,uncertain_pixels=int(unknown.sum()),one_pixel_tolerant_precision=float((p&binary_dilation(g,iterations=1)&valid).sum()/pred) if pred else None)
  else:row.update(foreground_evidence_iou=None,foreground_precision=None,foreground_recall=None)
  im=np.array(Image.open(x['original']).convert('RGB'));error=im.copy();error[p&~g&valid]=[255,40,40];error[g&~p&valid]=[30,120,255]
  canvas=Image.new('RGB',(1280,340),'white');draw=ImageDraw.Draw(canvas)
  for j,(arr,title) in enumerate([(im,'Original'),(g.astype('uint8')*255,'Original-only foreground'),(p.astype('uint8')*255,'Candidate visible mask'),(error,'Red=candidate-only; blue=foreground-only')]):
   src=Image.fromarray(arr).convert('RGB');thumb=ImageOps.contain(src,(310,300));canvas.paste(thumb,(j*320+(310-thumb.width)//2,30));draw.text((j*320+3,5),title,fill='black')
  out=O/x['id']/'comparison.jpg';canvas.save(out,quality=90)
  cards.append(f'<article><h2>{html.escape(x["id"])}</h2><img loading="lazy" src="{x["id"]}/comparison.jpg"><pre>{html.escape(json.dumps(row,ensure_ascii=False))}</pre></article>');rows.append(row)
 groups=defaultdict(list)
 for x in rows:
  if x['foreground_evidence_iou'] is not None:groups[x['dataset']+'/'+x['task']].append(x)
 stats={k:dict(n=len(v),mean_foreground_iou=float(np.mean([x['foreground_evidence_iou'] for x in v])),micro_iou=sum(x['intersection'] for x in v)/sum(x['union'] for x in v),min_foreground_iou=min(x['foreground_evidence_iou'] for x in v)) for k,v in groups.items()}
 report=dict(state='model_assisted_diagnostic_completed_human_acceptance_pending',total_audit=200,independent_model_annotations=len(rows),diagnostic_iou_samples=sum(x['foreground_evidence_iou'] is not None for x in rows),human_annotations=0,human_region_iou=None,complete_pixel_ground_truth=False,annotation_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),per_stratum=stats,results=rows,gate_promoted=False,limitations=['foreground evidence does not include indistinguishable white-on-white paint','gradient example uncertain','model review is not independent human adjudication','do not tune on the review annotations and then reuse the same scores as unbiased acceptance'])
 atomic_json(R/'reports/independent_model_region_audit.json',report)
 (O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>原图独立模型辅助审核</title><style>body{font:15px system-ui;margin:24px}img{max-width:100%}pre{white-space:pre-wrap}article{border-top:1px solid #ccc;padding:15px}</style><h1>48例原图盲审与前景重叠诊断</h1><p>先提交原图标注，再读取候选mask；模型辅助前景标注不是人工像素真值。47例可计算诊断IoU，1例渐变保持NA。200例人工验收尚未完成。</p>'+''.join(cards))
 print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
