"""Validate declared human blind annotations; no files => pending, never fake GT."""
from pathlib import Path
from collections import defaultdict
import base64,hashlib,io,json
import numpy as np
from PIL import Image
from runtime import atomic_json,update_protocol
R=Path('/storage/zjs/res/selection_v2');AUDIT=R/'visibility/full_pool_audit_200_v4';INBOX=R/'annotations/inbox'

def binary_png(value,width,height):
 if not value.startswith('data:image/png;base64,'):raise ValueError('mask must be embedded PNG')
 raw=base64.b64decode(value.split(',',1)[1],validate=True)
 with Image.open(io.BytesIO(raw)) as im:
  if im.size!=(width,height):raise ValueError('mask dimensions do not match original')
  # UI green brush is translucent; empty canvas has alpha0. Grayscale files
  # are accepted as binary masks if deliberately provided by a reviewer.
  a=np.asarray(im)
  return (a[...,3]>0) if im.mode=='RGBA' else np.asarray(im.convert('L'))>127

def main():
 INBOX.mkdir(parents=True,exist_ok=True);samples={s['id']:s for s in json.loads((AUDIT/'manifest.json').read_text())['examples']}
 rows={};errors=[];sources=[]
 for path in sorted(INBOX.glob('*.json')):
  try:
   doc=json.loads(path.read_text());assert doc['schema']=='selection-v2-independent-mask-v1','unsupported schema'
   assert doc['manifest']==str(AUDIT/'manifest.json'),'wrong manifest'
   sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
   for a in doc['annotations']:
    try:
     s=samples[a['id']];assert a['sample_id']==s['sample_id'],'wrong source sample'
     assert a.get('reviewer_kind')=='human','model labels cannot satisfy human acceptance'
     assert a.get('reviewer','').strip(),'reviewer identity absent'
     status=json.loads((Path(s['output'])/'render_status.json').read_text());eligible=bool(status.get('alignment_verified'))
     row=dict(id=a['id'],reviewer=a['reviewer'],kind='human',task=s.get('source_task',s['task']),dataset=s['dataset'])
     if eligible:
      assert a.get('independent_before_candidate_reveal') is True,'mask not declared blind before reveal'
      assert (a['width'],a['height'])==(s['width'],s['height']),'original dimension mismatch'
      g=binary_png(a['mask_png'],s['width'],s['height']);p=np.array(Image.open(Path(s['output'])/'relevance.png').convert('L'))>0
      u=int((g|p).sum());assert u>0,'empty mask union requires adjudication'
      row.update(iou=float((g&p).sum()/u),mask_sha256=hashlib.sha256(g.tobytes()).hexdigest(),original_sha256=hashlib.sha256(Path(s['input']).read_bytes()).hexdigest(),state='independent_mask_reviewed')
     else:
      assert a.get('review_status')=='unsupported_verified','unsupported inventory not reviewed'
      assert a.get('status')==status['state'],'stale source status'
      assert a.get('note','').strip(),'unsupported decision needs explanation'
      row.update(iou=None,state='unsupported_verified',note=a['note'])
     assert a['id'] not in rows or rows[a['id']]==row,'conflicting duplicate annotation; adjudicate explicitly'
     rows[a['id']]=row
    except Exception as e:errors.append(dict(file=str(path),id=a.get('id'),error=str(e)))
  except Exception as e:errors.append(dict(file=str(path),error=str(e)))
 groups=defaultdict(list)
 for row in rows.values():
  if row['iou'] is not None:groups[row['dataset']+'/'+row['task']].append(row['iou'])
 stats={k:dict(n=len(v),mean_iou=float(np.mean(v)),min_iou=min(v),passed=float(np.mean(v))>=.9 and min(v)>=.8) for k,v in groups.items()}
 pending=sorted(set(samples)-set(rows));complete=not pending and not errors
 passed=complete and bool(stats) and all(v['passed'] for v in stats.values())
 result=dict(state='accepted' if passed else 'pending_annotations' if pending else 'needs_adjudication',total_audit=200,reviewed_human=len(rows),independent_mask_count=sum(x['iou'] is not None for x in rows.values()),pending_ids=pending,per_stratum=stats,errors=errors,source_files=sources,thresholds=dict(mean_iou_per_supported_stratum_min=.9,min_iou_per_sample_min=.8),human_region_iou=float(np.mean([x['iou'] for x in rows.values() if x['iou'] is not None])) if groups else None,quality_gate_promoted=passed)
 atomic_json(R/'reports/human_region_acceptance.json',result)
 update_protocol('quality_gates',dict(visibility_real_200_reviewed=passed))
 print(json.dumps({k:v for k,v in result.items() if k!='pending_ids'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
