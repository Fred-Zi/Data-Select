"""CPU-only actual Swift training-template audit on the fixed 200 examples."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np
from image_budget import configure_training_environment,verify,TRAINING_CONTRACT
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    configure_training_environment()
    from swift.model import get_model_processor
    from swift.template import get_template
    started=time.time()
    _,processor=get_model_processor('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',model_type='qwen3_vl',
                                   load_model=False,download_model=False)
    # qwen_vl_utils alone does smart_resize to the same min/max as scoring.
    # A separate template.max_pixels pre-resize changes grid rounding.
    template=get_template(processor,max_length=262144,max_pixels=None);template.set_mode('train')
    native={r['id']:r for r in json.loads((ROOT/'reports/diagnostic_lengths.json').read_text())['results']}
    manifest=json.loads((ROOT/'visibility/full_pool_audit_200_v4/manifest.json').read_text());results=[]
    for sample in manifest['examples']:
        report=dict(id=sample['id'],dataset=sample['dataset'],task=sample.get('source_task',sample['task']))
        try:
            row=dict(messages=deepcopy(sample['prefill_messages'])+[dict(role='assistant',content=sample['code'])],
                     images=[sample['input']] if sample.get('input') else [])
            encoded=template.encode(row);grids=verify(encoded)
            labels=np.asarray(encoded['labels']);ids=np.asarray(encoded['input_ids'])
            supervised=np.flatnonzero(labels!=-100)
            assert len(supervised)>0,'No supervised answer tokens'
            assert np.array_equal(ids[supervised],labels[supervised]),'Supervision changes source token IDs'
            expected=native[sample['id']]
            report.update(state='counted',training_tokens=len(ids),supervised_tokens=len(supervised),
                prefill_tokens=int(supervised[0]),hf_full_tokens=expected['full_tokens'],
                hf_length_delta=len(ids)-expected['full_tokens'],image_grid_thw=grids,
                hf_grid_matches=grids==expected['image_grid_thw'],within_16384=len(ids)<=16384,
                within_32768=len(ids)<=32768)
        except Exception as exc:
            report.update(state='failed',error=type(exc).__name__+':'+str(exc)[:500])
        results.append(report);print(json.dumps(report),flush=True)
        atomic_json(ROOT/'reports/training_template_audit.json',dict(state='running',completed=len(results),total=200,results=results))
    valid=[r for r in results if r['state']=='counted']
    mismatches=[r['id'] for r in valid if not r['hf_grid_matches']]
    # Probe only marker binding with a known synthetic image; these are not
    # original-image encodings or training records, and never enter SFT.
    literals=[]
    anomalies=json.loads((ROOT/'reports/placeholder_anomalies_raw.json').read_text())
    for anomaly in anomalies:
        row=dict(messages=deepcopy(anomaly['messages']),images=
                 ['/storage/zjs/data/selection_v2_synthetic_pilot_16384/input.png']*anomaly['image_count'])
        encoded=template.encode(row);verify(encoded)
        decoded=processor.tokenizer.decode(encoded['input_ids'],skip_special_tokens=False)
        expected=sum(m['content'].count('<image>') for m in anomaly['messages'])-anomaly['image_count']
        assert decoded.count('<image>')==expected,(anomaly['key'],'Literal tags changed')
        assert len(encoded.get('image_grid_thw',[]))==anomaly['image_count']
        literals.append(dict(key=anomaly['key'],literal_tags_preserved=expected))
    summary=dict(state='passed' if len(valid)==200 and not mismatches else 'failed',
        total=len(results),counted=len(valid),failures=len(results)-len(valid),grid_mismatches=mismatches,
        length_deltas=dict(Counter(str(r['hf_length_delta']) for r in valid)),
        within_16384=sum(r['within_16384'] for r in valid),within_32768=sum(r['within_32768'] for r in valid),
        max_training_tokens=max((r['training_tokens'] for r in valid),default=0),
        training_image_contract=TRAINING_CONTRACT,template_max_pixels=None,
        image_min_token_num=64,image_max_token_num=1024,elapsed_seconds=time.time()-started,
        literal_binding_probes=dict(rows=len(literals),state='passed',synthetic_image_substitution=True,
                                   original_image_pixels_not_tested_here=True),
        corpus_representative=False,final_training_protocol_frozen=False,results=results)
    atomic_json(ROOT/'reports/training_template_audit.json',summary)
    if summary['state']!='passed':raise RuntimeError('Training-template audit needs investigation')


if __name__=='__main__':main()
