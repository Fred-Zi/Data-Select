"""Exact native-template lengths on the fixed 200 diagnostics, CPU only.

This is calibration, not a corpus eligibility decision or a representative
estimate of how many full-pool samples fit a context window.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np
from transformers import AutoProcessor
from adapter import canonical_prefill,user_instruction_positions
from runtime import atomic_json
from image_budget import configure,verify,CONTRACT

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    started=time.time()
    processor=configure(AutoProcessor.from_pretrained('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True))
    manifest=ROOT/'visibility/full_pool_audit_200_v4/manifest.json'
    examples=json.loads(manifest.read_text())['examples'];results=[]
    for sample in examples:
        try:
            raw=[dict(bytes=Path(sample['input']).read_bytes())] if sample.get('input') else []
            record=dict(messages=sample['prefill_messages']+[dict(role='assistant',content=sample['code'])],images=raw)
            conversation,images,answer=canonical_prefill(record,'janus')
            prefix=processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
            full=processor.apply_chat_template(conversation+[dict(role='assistant',content=[dict(type='text',text=answer)])],
                                               tokenize=False,add_generation_prompt=False)
            kwargs=dict(return_tensors='pt')
            if images:kwargs['images']=images
            pre=processor(text=[prefix],**kwargs)
            complete=processor(text=[full],**kwargs)
            a=pre['input_ids'][0];b=complete['input_ids'][0]
            assert a.tolist()==b[:len(a)].tolist(),'final assistant template prefix changed'
            grids=pre.get('image_grid_thw')
            grid=[] if grids is None else grids.tolist()
            verify(pre);verify(complete)
            queries=user_instruction_positions(processor.tokenizer,a.numpy(),processor.tokenizer.convert_tokens_to_ids('<|image_pad|>'))
            image_positions=np.flatnonzero(a.numpy()==processor.tokenizer.convert_tokens_to_ids('<|image_pad|>'))
            causal_queries=sum(q>int(image_positions[0]) for q in queries) if len(image_positions) else 0
            row=dict(id=sample['id'],dataset=sample['dataset'],task=sample.get('source_task',sample['task']),
                     image_count=len(images),state='counted',prefill_tokens=len(a),supervised_tokens=len(b)-len(a),
                     full_tokens=len(b),image_grid_thw=grid,within_8192=len(b)<=8192,within_16384=len(b)<=16384,
                     focus_prefill_within_8192=len(a)<=8192,user_instruction_queries=len(queries),
                     user_queries_with_causal_vision=causal_queries,
                     scal_instruction_attention_possible=bool(causal_queries))
        except Exception as exc:
            row=dict(id=sample['id'],dataset=sample['dataset'],task=sample.get('source_task',sample['task']),
                     state='failed',error=type(exc).__name__+':'+str(exc)[:400])
        results.append(row);print(json.dumps(row),flush=True)
        atomic_json(ROOT/'reports/diagnostic_lengths.json',dict(state='running',completed=len(results),total=len(examples),results=results))
    valid=[r for r in results if r['state']=='counted'];by_task={}
    for d,t in sorted({(r['dataset'],r['task']) for r in results}):
        rows=[r for r in valid if r['dataset']==d and r['task']==t]
        by_task[d+'/'+t]=dict(counted=len(rows),full_8192=sum(r['within_8192'] for r in rows),
           full_16384=sum(r['within_16384'] for r in rows),focus_prefill_8192=sum(r['focus_prefill_within_8192'] for r in rows),
           max_full_tokens=max((r['full_tokens'] for r in rows),default=None),
           image_rows=sum(r['image_count']>0 for r in rows),
           scal_instruction_attention_possible=sum(r['scal_instruction_attention_possible'] for r in rows))
    atomic_json(ROOT/'reports/diagnostic_lengths.json',dict(state='completed',manifest=str(manifest),total=len(results),
        failures=len(results)-len(valid),max_pixels=1048576,pixel_budget_contract=CONTRACT,full_8192=sum(r['within_8192'] for r in valid),
        full_16384=sum(r['within_16384'] for r in valid),per_task=by_task,results=results,
        elapsed_seconds=time.time()-started,corpus_representative=False,training_protocol_frozen=False))


if __name__=='__main__':main()
