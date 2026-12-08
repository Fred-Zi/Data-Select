"""Compare the same 200 IDs without relaxing alignment or inferring human truth."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    old=ROOT/'visibility/full_pool_audit_200_v3'
    new=ROOT/'visibility/full_pool_audit_200_v4'
    a=json.loads((old/'manifest.json').read_text())['examples']
    b=json.loads((new/'manifest.json').read_text())['examples']
    assert {s['sample_id'] for s in a}=={s['sample_id'] for s in b}
    previous={s['id']:s for s in a};rows=[]
    for sample in b:
        p=new/sample['id'];q=old/sample['id']
        before=json.loads((q/'render_status.json').read_text());after=json.loads((p/'render_status.json').read_text())
        assert sample['code']==previous[sample['id']]['code']
        assert sample.get('prefill_messages')==previous[sample['id']].get('prefill_messages')
        row=dict(id=sample['id'],previous_state=before['state'],state=after['state'],
                 previous_aligned=bool(before.get('alignment_verified')),aligned=bool(after.get('alignment_verified')))
        if row['previous_aligned']:
            assert row['aligned'],('previously_verified_input_lost',row)
            old_image=np.asarray(Image.open(q/'render.png'));new_image=np.asarray(Image.open(p/'render.png'))
            assert np.array_equal(old_image,new_image),('verified_baseline_changed',row)
            old_mask=np.asarray(Image.open(q/'relevance.png'));new_mask=np.asarray(Image.open(p/'relevance.png'))
            row['changed_mask_pixels']=int((old_mask!=new_mask).sum())
        rows.append(row)
    report=dict(state='passed',same_200_ids=True,source_answers_and_prefill_unchanged=True,
        previous_verified_inputs_preserved=True,previous_verified_baselines_pixel_identical=True,
        previous_aligned=sum(r['previous_aligned'] for r in rows),aligned=sum(r['aligned'] for r in rows),
        previous_timeouts=sum(r['previous_state']=='render_timeout' for r in rows),
        timeouts=sum(r['state']=='render_timeout' for r in rows),
        changed_masks=[r for r in rows if r.get('changed_mask_pixels',0)],results=rows)
    atomic_json(ROOT/'reports/visibility_v4_comparison.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
