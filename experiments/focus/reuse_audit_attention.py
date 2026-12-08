"""Recompute changed visibility scores using verified identical-input cached attention."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from focus import layer_focus,project_area,target_area
from runtime import atomic_json
from image_budget import CONTRACT,MAX_PIXELS

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    old=ROOT/'visibility/full_pool_audit_200_v3';new=ROOT/'visibility/full_pool_audit_200_v4'
    a={s['id']:s for s in json.loads((old/'manifest.json').read_text())['examples']}
    b=json.loads((new/'manifest.json').read_text())['examples'];rows=[];rejected=[]
    lengths=json.loads((ROOT/'reports/diagnostic_lengths.json').read_text())
    assert lengths.get('pixel_budget_contract')==CONTRACT and lengths['state']=='completed'
    lengths={r['id']:r for r in lengths['results']}
    for sample in b:
        source=old/sample['id'];dest=new/sample['id'];p=source/'attention.npz'
        status=json.loads((dest/'render_status.json').read_text())
        if not p.exists() or not status.get('alignment_verified'):continue
        previous=a[sample['id']]
        assert previous.get('prefill_messages')==sample.get('prefill_messages')
        assert previous['code']==sample['code']
        digest=lambda file:hashlib.sha256(Path(file).read_bytes()).hexdigest()
        assert digest(previous['input'])==digest(sample['input'])
        cache=np.load(p);grid=tuple(cache['grid']);attention=cache['attention']
        length=lengths[sample['id']]
        actual_grid=length.get('image_grid_thw',[])
        expected_grid=(actual_grid[0][1]//2,actual_grid[0][2]//2) if len(actual_grid)==1 else None
        old_status=json.loads((source/'focus_status.json').read_text())
        if grid!=expected_grid or grid[0]*grid[1]*32**2>MAX_PIXELS or old_status.get('sequence_length')!=length.get('prefill_tokens'):
            # Keep legacy evidence without advertising it as current scoring.
            for name in ['attention.npz','focus_status.json']:
                current=dest/name
                if current.exists():current.replace(dest/(name+'.legacy_pixel_budget'))
            rejected.append(dict(id=sample['id'],legacy_grid=list(map(int,grid)),registered_grid=expected_grid))
            continue
        relevance=np.asarray(Image.open(dest/'relevance.png'),dtype=float)/255
        target=target_area(relevance)
        assert target is not None
        scores=layer_focus(attention,project_area(np.ones_like(relevance),grid),project_area(target,grid))
        assert scores is not None
        report=old_status
        report.update(state='scored',layers=scores.tolist(),focus_all=float(scores.mean()),focus_mid=float(scores[12:25].mean()),
            cached_attention_source=str(p),attention_recomputed=False,
            cache_contract='identical_input_image_bytes_and_native_prefill; unchanged_model_query_and_grid',
            relevance_sha256=digest(dest/'relevance.png'),render_version=status['version'],
            pixel_budget_contract=CONTRACT,image_grid_thw=actual_grid)
        shutil.copyfile(p,dest/'attention.npz');atomic_json(dest/'focus_status.json',report)
        rows.append(dict(id=sample['id'],focus_all=report['focus_all'],focus_mid=report['focus_mid']))
    assert len(rows)+len(rejected)==24,('expected_24_preexisting_verified_caches',len(rows),len(rejected))
    atomic_json(ROOT/'reports/cached_attention_reuse.json',dict(state='passed',total=len(rows),results=rows,
        rejected_for_grid_or_budget=rejected,no_gpu_required=True,new_real_region_annotation=False,
        pixel_budget_contract=CONTRACT))
    print('recomputed scores from identical-input caches',len(rows),flush=True)


if __name__=='__main__':main()
