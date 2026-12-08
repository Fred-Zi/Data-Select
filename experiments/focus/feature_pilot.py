"""24-example feature/loss extraction pilot, strictly no final subset ranking."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from adapter import canonical_prefill,user_instruction_positions
from attention import QueryAttention
from focus import image_mapping
from runtime import atomic_json
from image_budget import configure,verify


def main():
    torch.set_num_threads(4)
    path='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
    model=Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,
          device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    processor=configure(AutoProcessor.from_pretrained(path,local_files_only=True))
    manifest=json.loads(Path('/storage/zjs/res/selection_v2/visibility/examples/manifest.json').read_text())
    output=Path('/storage/zjs/res/selection_v2/pilots/features');output.mkdir(parents=True,exist_ok=True)
    prism=[];scal=[];ids=[];results=[]
    for sample in manifest['examples']:
        report=dict(id=sample['id'])
        try:
            spec=json.loads((Path(sample['output'])/'sample.json').read_text())
            record=dict(user_content=spec['prompt'],assistant_content=spec['code'],image=Path(spec['input']).read_bytes())
            conversation,images,answer=canonical_prefill(record,'vinci')
            text=processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=images,return_tensors='pt');verify(inputs);inputs=inputs.to('cuda')
            tokens=inputs['input_ids'][0].cpu().numpy()
            maps=image_mapping(tokens,inputs['image_grid_thw'].cpu().numpy(),model.config.image_token_id,
                               model.config.vision_config.spatial_merge_size,
                               inputs['mm_token_type_ids'][0].cpu().numpy() if 'mm_token_type_ids' in inputs else None)
            positions=np.concatenate([m['positions'] for m in maps]).tolist()
            queries=user_instruction_positions(processor.tokenizer,tokens,model.config.image_token_id)
            if not queries:raise ValueError('Empty instruction query set')
            if len(tokens)>8192:raise ValueError('Pilot context exceeds 8192')
            collector=QueryAttention(queries,positions).attach(model,layers={0})
            capture={}
            def hidden_hook(module,args,output_hidden):
                capture['first']=output_hidden[0,positions].float().cpu()
            handle=model.model.language_model.layers[0].register_forward_hook(hidden_hook)
            try:
                with torch.inference_mode():model.model(**inputs,use_cache=False)
            finally:handle.remove();collector.close()
            visual=capture['first'].numpy()
            distribution=collector.rows[0].mean(dim=0).numpy()
            if distribution.sum()<=0:
                raise ValueError('Instruction cannot attend to vision tokens; explicit unsupported branch')
            order=np.argsort(-distribution,kind='stable')
            # Official extraction includes the first token exceeding 90% mass.
            number=min(len(order),max(1,int((np.cumsum(distribution[order]/distribution.sum())<=.9).sum())+1))
            selected=order[:number]
            prism.append(visual.mean(axis=0));scal.append(visual[selected].mean(axis=0));ids.append(sample['id'])
            full_conversation=conversation+[{'role':'assistant','content':[{'type':'text','text':answer}]}]
            full_text=processor.apply_chat_template(full_conversation,tokenize=False,add_generation_prompt=False)
            full=processor(text=[full_text],images=images,return_tensors='pt');verify(full);full=full.to('cuda')
            full_ids=full['input_ids'][0]
            prefix=len(tokens)
            assert np.array_equal(full_ids[:prefix].cpu().numpy(),tokens),'Assistant prefix alignment changed'
            report.update(state='features_extracted',visual_tokens=len(positions),user_query_tokens=len(queries),
                          scal_selected_tokens=number,layer='decoder_0_output_before_deepstack_addition',
                          full_tokens=len(full_ids))
            if len(full_ids)<=8192:
                with torch.inference_mode():
                    hidden=model.model(**full,use_cache=False).last_hidden_state
                    losses=[]
                    # Shift explicitly: logits at p-1 predict supervised token p.
                    for start in range(prefix,len(full_ids),64):
                        end=min(len(full_ids),start+64)
                        logits=model.lm_head(hidden[:,start-1:end-1]).float()
                        losses.append(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),full_ids[start:end],reduction='sum').item())
                    report.update(assistant_mean_nll=float(sum(losses)/(len(full_ids)-prefix)),
                                  assistant_tokens=len(full_ids)-prefix,nll_includes_template_end=True)
                    del hidden,logits
            else:report['nll_status']='unsupported_context_length'
        except Exception as exc:
            report.update(state='pilot_failed',error=type(exc).__name__+':'+str(exc)[:500])
        results.append(report);print(json.dumps(report),flush=True)
        atomic_json(output/'report.json',dict(state='running',results=results))
    if ids:
        np.savez(output/'representations.npz',ids=ids,prism=np.stack(prism).astype(np.float16),
                 scal=np.stack(scal).astype(np.float16))
    atomic_json(output/'report.json',dict(state='pilot_finished',results=results,
         caveat='first-layer/deepstack boundary adaptation explicit; no full-pool ranking or final SFT'))


if __name__=='__main__':main()
