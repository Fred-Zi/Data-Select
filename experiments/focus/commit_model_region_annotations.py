"""Candidate-blind original-image model-assisted raster labels, not human GT.

Annotation definition and original-only heuristics are committed BEFORE candidate
masks are read. The model reviewed original contact sheets; code/DOM/reference
renders/attention are not inputs. Ambiguous gradients and white-on-white paint
are not silently declared negative. Results are diagnostics, never human IoU.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from runtime import atomic_json
R=Path('/storage/zjs/res/selection_v2');O=R/'visibility/independent_model_review_v1'
REVIEWER='Codex visual review; original-only foreground raster assistance'
# IDs reviewed in four original-only contact sheets, no candidate-mask display.
IDS='004 006 010 013 026 028 029 041 047 048 056 062 066 069 080 081 082 083 084 085 086 087 088 089 090 091 092 093 094 095 096 097 098 099 103 105 109 112 160 162 165 168 169 175 176 177 178 179'.split()

def main():
 O.mkdir(exist_ok=True);destination=O/'annotations.json'
 if destination.exists():raise ValueError('Committed annotations immutable; use a new version')
 policy=dict(schema='model-original-only-foreground-v1',reviewer_kind='model',independent_before_candidate_mask_read=True,
   foreground='visible chromatic/ink evidence contrasted with white canvas; SVG093 is a deliberately opaque dark tile',
   uncertainty='within8/255 of white, near-white antialias, gradients, white-on-white paint and object/background semantics remain uncertain; cannot establish complete pixel GT',
   preregistered_comparison=dict(candidate_positive='relevance>0',mask_iou='foreground support, original pixel coordinates',boundary_tolerance_pixels=1),
   gates_promoted=False,human_annotations_created=0)
 atomic_json(O/'annotation_policy.json',policy);rows=[]
 samples=json.loads((R/'visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples']
 for s in sorted(samples,key=lambda x:x['id']):
  if s['id'][:3] not in IDS:continue
  im=np.array(Image.open(s['input']).convert('RGB'));a=255-im.astype(np.int16)
  mask=np.max(a,axis=-1)>8;uncertain=(np.max(a,axis=-1)>0)&~mask
  note='Original shows visible content on white canvas; near-white antialias retained as uncertain.'
  reliable=True
  if s['id'].startswith('041'):
   reliable=False;note='Full-page blue gradient: content/background cannot be independently segmented by this original-only rule.'
   uncertain=np.ones(mask.shape,dtype=bool);mask[:]=False
  if s['id'].startswith('093'):
   mask[:]=True;uncertain[:]=False;note='Original is an opaque dark logo tile; both the tile and lettering are visibly rendered; object/canvas semantics still require human review.'
  d=O/s['id'];d.mkdir(exist_ok=True)
  Image.fromarray(mask.astype('uint8')*255).save(d/'original_foreground.png')
  Image.fromarray(uncertain.astype('uint8')*255).save(d/'uncertain.png')
  rows.append(dict(id=s['id'],sample_id=s['sample_id'],dataset=s['dataset'],task=s.get('source_task',s['task']),width=im.shape[1],height=im.shape[0],original=s['input'],original_sha256=hashlib.sha256(Path(s['input']).read_bytes()).hexdigest(),mask=str(d/'original_foreground.png'),uncertain=str(d/'uncertain.png'),reviewer=REVIEWER,reviewer_kind='model',independent_before_candidate_mask_read=True,complete_pixel_ground_truth=False,diagnostic_mask_available=reliable,note=note))
 assert len(rows)==48
 atomic_json(destination,dict(**policy,annotations=rows))
 print('committed_original_only_model_annotations',len(rows),hashlib.sha256(destination.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
