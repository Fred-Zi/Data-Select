"""Check preregistered radii on reserved audit originals, never benchmarks."""
from pathlib import Path
import json,io
from collections import Counter
from PIL import Image
from audit import image_info
from runtime import atomic_json
R=Path('/storage/zjs/res/selection_v2')

def main():
 samples=json.loads((R/'visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples'];positives=[];originals={}
 for s in samples:
  if not s.get('input'):continue
  im=Image.open(s['input']).convert('RGB');buf=io.BytesIO();im.save(buf,format='PNG');h=int(image_info(buf.getvalue())['phash'],16);originals[s['id']]=h
  for scale,q in [(1,95),(.75,95),(.5,92)]:
   resized=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS);b=io.BytesIO();resized.save(b,format='JPEG',quality=q)
   hh=int(image_info(b.getvalue())['phash'],16);positives.append(dict(id=s['id'],scale=scale,jpeg_quality=q,hamming=(h^hh).bit_count()))
 # Distinct visible content was checked in the original-only contact sheets.
 prefixes=['004','013','026','041','047','048','056','062','066','069','080','081','082','084','085','088','089','090','091','092','094','096','097','098','099','178']
 hs=[(k,v) for k,v in originals.items() if k[:3] in prefixes];neg=[]
 for i,(a,ha) in enumerate(hs):
  for b,hb in hs[:i]:neg.append(dict(a=a,b=b,hamming=(ha^hb).bit_count()))
 report=dict(state='completed_reserved_audit_radius_validation',source='200 reserved audit records, never formal benchmark images/results',audit_images=len(originals),positive_transform_pairs=len(positives),distinct_content_negative_pairs=len(neg),positive_recall_by_radius={str(r):sum(x['hamming']<=r for x in positives)/len(positives) for r in [0,2,4,8]},negative_candidate_rate_by_radius={str(r):sum(x['hamming']<=r for x in neg)/len(neg) for r in [0,2,4,8]},positive_distance_counts=dict(Counter(x['hamming'] for x in positives)),preregistered_group_radius=4,preregistered_benchmark_quarantine_radius=8,threshold_changed=False,limitations=['transform robustness is diagnostic, not proof all near duplicates are found','pHash is low-information for blank/color/layout-colliding images','negative pairs are model-reviewed semantic distinctions, not independent human labels'])
 atomic_json(R/'reports/near_audit_calibration.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
