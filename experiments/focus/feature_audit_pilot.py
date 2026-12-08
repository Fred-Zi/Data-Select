"""Native-message feature feasibility on both pools; never rank the full pool."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from adapter import canonical_prefill,user_instruction_positions,PLACEHOLDER_CONTRACT
from attention import QueryAttention
from focus import image_mapping
from image_budget import configure,verify,CONTRACT
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    torch.set_num_threads(4)
    manifest_path=ROOT/'visibility/full_pool_audit_200_v4/manifest.json'
    manifest=json.loads(manifest_path.read_text());groups=defaultdict(list)
    for sample in manifest['examples']:
        spec=json.loads((Path(sample['output'])/'sample.json').read_text())
        if not spec.get('input'):continue
        groups[(sample['dataset'],sample.get('source_task',sample['task']))].append((sample,spec))
    # Three image examples per native task; include unsupported visibility types.
    selected=[row for key in sorted(groups) for row in groups[key][:3]]
    output=ROOT/'pilots/features_native_correct_budget';output.mkdir(parents=True,exist_ok=True)
    assert not (output/'report.json').exists(),'Pilot output already exists'
    model_path='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,
            device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    processor=configure(AutoProcessor.from_pretrained(model_path,local_files_only=True))
    results=[];features={'prism':[],'scal':[]};ids={'prism':[],'scal':[]}
    for sample,spec in selected:
        started=time.time();report=dict(id=sample['id'],dataset=sample['dataset'],task=sample.get('source_task',sample['task']))
        try:
            raw=Path(spec['input']).read_bytes()
            if 'prefill_messages' not in spec:raise ValueError('Native prefill messages missing')
            conversation,images,_=canonical_prefill(dict(messages=spec['prefill_messages']+
                    [dict(role='assistant',content=spec['code'])],images=[dict(bytes=raw)]),'janus')
            text=processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=images,return_tensors='pt');grids=verify(inputs)
            tokens=inputs['input_ids'][0].numpy();report.update(sequence_length=len(tokens),image_grid_thw=grids)
            if len(tokens)>8192:
                report.update(state='unsupported_context_length',prism_status='unsupported_context_length',
                              scal_status='unsupported_context_length');continue
            maps=image_mapping(tokens,inputs['image_grid_thw'].numpy(),model.config.image_token_id,
                  model.config.vision_config.spatial_merge_size,
                  inputs['mm_token_type_ids'][0].numpy() if 'mm_token_type_ids' in inputs else None)
            positions=np.concatenate([m['positions'] for m in maps]).tolist()
            queries=user_instruction_positions(processor.tokenizer,tokens,model.config.image_token_id)
            possible=any(q>min(positions) for q in queries)
            # Do not move images or add assistant-header queries to native ScalSelect.
            report.update(visual_tokens=len(positions),user_query_tokens=len(queries),
                          user_queries_after_first_image=sum(q>min(positions) for q in queries))
            inputs=inputs.to('cuda');capture={};collector=None
            def hook(module,args,out):capture['visual']=out[0,positions].detach().float().cpu().numpy()
            handle=model.model.language_model.layers[0].register_forward_hook(hook)
            if possible:collector=QueryAttention(queries,positions).attach(model,layers={0})
            try:
                with torch.inference_mode():model.model(**inputs,use_cache=False)
            finally:
                handle.remove()
                if collector is not None:collector.close()
            visual=capture['visual'];features['prism'].append(visual.mean(axis=0));ids['prism'].append(sample['id'])
            report.update(state='processed',prism_status='extracted',
                          feature_layer='decoder_0_output_before_deepstack_addition')
            if collector is None:report['scal_status']='unsupported_native_causal_order'
            else:
                distribution=collector.rows[0].mean(dim=0).numpy()
                if not np.isfinite(distribution).all() or distribution.sum()<=0:
                    raise ValueError('Invalid instruction-to-vision attention mass')
                order=np.argsort(-distribution,kind='stable')
                number=min(len(order),int((np.cumsum(distribution[order]/distribution.sum())<=.9).sum())+1)
                features['scal'].append(visual[order[:number]].mean(axis=0));ids['scal'].append(sample['id'])
                report.update(scal_status='extracted',scal_selected_tokens=number,
                              instruction_vision_attention_mass=float(distribution.sum()))
        except Exception as exc:
            report.update(state='failed',error=type(exc).__name__+':'+str(exc)[:500])
        finally:
            report['elapsed_seconds']=time.time()-started;results.append(report);print(json.dumps(report),flush=True)
            atomic_json(output/'report.json',dict(state='running',results=results))
    for method in features:
        if features[method]:np.savez_compressed(output/(method+'_representations.npz'),
                ids=ids[method],features=np.stack(features[method]).astype(np.float32))
    summary=dict(state='completed',scope='diagnostic_feature_feasibility_only',manifest=str(manifest_path),
        total=len(selected),counts=dict(Counter(r['state'] for r in results)),
        extracted={k:len(v) for k,v in ids.items()},pixel_budget_contract=CONTRACT,
        placeholder_contract=PLACEHOLDER_CONTRACT,source_message_order_preserved=True,
        loss_extraction_not_part_of_this_pilot=True,formal_selection_ranking=False,results=results)
    atomic_json(output/'report.json',summary)
    atomic_json(ROOT/'reports/native_feature_pilot.json',summary)
    if any(r['state']=='failed' for r in results):raise RuntimeError('Feature pilot has unexpected failures; inspect report')


if __name__=='__main__':main()
