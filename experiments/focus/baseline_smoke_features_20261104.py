"""Qwen3-VL real-data extraction for PRISM, ScalSelect, PPL, EL2N, DataTailor.

All outputs are a feasibility probe. This does not train or rank the full corpus.
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from adapter import canonical_prefill,user_instruction_positions
from attention import QueryAttention
from focus import image_mapping
from image_budget import configure,verify
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_smoke_20261104')
MODEL='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'

def encode(processor,sample,answer=False):
    raw=[dict(bytes=Path(p).read_bytes()) for p in sample['images']]
    conv,images,target=canonical_prefill(dict(messages=sample['messages'],images=raw),'janus')
    if answer:conv=conv+[dict(role='assistant',content=[dict(type='text',text=target)])]
    text=processor.apply_chat_template(conv,tokenize=False,add_generation_prompt=not answer)
    inputs=processor(text=[text],images=images or None,return_tensors='pt')
    verify(inputs)
    return inputs

def main():
    torch.set_num_threads(4);start=time.time();torch.manual_seed(42)
    manifest=json.loads((OUT/'manifest.json').read_text())
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    features={k:[] for k in ['prism','scal','datatailor']};ids={k:[] for k in features};results=[]
    for sample in manifest['examples']:
        tick=time.time();report={k:sample[k] for k in ['id','dataset','task']}
        try:
            pre=encode(processor,sample);full=encode(processor,sample,True)
            pids=pre['input_ids'][0].numpy();tids=full['input_ids'][0].numpy();prefix=len(pids)
            assert np.array_equal(tids[:prefix],pids), 'Assistant prefix mismatch'
            assert len(tids)<=4096, ('No truncation allowed',len(tids))
            assert len(tids)==sample['frozen_full_tokens'],('Frozen length mismatch',len(tids),sample['frozen_full_tokens'])
            report.update(full_tokens=len(tids),prefill_tokens=prefix,answer_tokens=len(tids)-prefix)
            if sample['images']:
                maps=image_mapping(pids,pre['image_grid_thw'].numpy(),model.config.image_token_id,
                    model.config.vision_config.spatial_merge_size,
                    pre['mm_token_type_ids'][0].numpy() if 'mm_token_type_ids' in pre else None)
                positions=np.concatenate([m['positions'] for m in maps]).tolist()
                queries=user_instruction_positions(processor.tokenizer,pids,model.config.image_token_id)
                collector=QueryAttention(queries,positions).attach(model,layers={0}) if any(q>min(positions) for q in queries) else None
                capture={}
                def hook(mod,args,out):capture['visual']=out[0,positions].detach().float().cpu().numpy()
                h=model.model.language_model.layers[0].register_forward_hook(hook)
                try:
                    with torch.inference_mode():model.model(**pre.to('cuda'),use_cache=False)
                finally:
                    h.remove()
                    if collector:collector.close()
                visual=capture['visual'];features['prism'].append(visual.mean(0));ids['prism'].append(sample['id'])
                report['prism']='extracted'
                if collector:
                    a=collector.rows[0].mean(0).numpy();assert a.sum()>0 and np.isfinite(a).all()
                    order=np.argsort(-a,kind='stable');n=min(len(a),int((np.cumsum(a[order]/a.sum())<=.9).sum())+1)
                    features['scal'].append(visual[order[:n]].mean(0));ids['scal'].append(sample['id'])
                    report.update(scal='extracted',scal_vision_tokens=n)
                else:report['scal']='unsupported_native_causal_order'
            else:report.update(prism='unsupported_no_image',scal='unsupported_no_image')
            capture={}
            def last_hook(mod,args,out):capture['prenorm']=out.detach()
            h=model.model.language_model.layers[-1].register_forward_hook(last_hook)
            try:
                with torch.inference_mode():hidden=model.model(**full.to('cuda'),use_cache=False).last_hidden_state
            finally:h.remove()
            with torch.inference_mode():
                # DataTailor official source reads all valid hidden tokens before final RMSNorm.
                all_hidden=capture.pop('prenorm')[0].float()
                s=torch.linalg.svdvals(all_hidden);q=s/s.sum();positive=q[q>0]
                report.update(datatailor_entropy=float(-(positive*positive.log()).sum()),
                              datatailor_tau=float(q.max()))
                features['datatailor'].append(all_hidden[-1].cpu().numpy());ids['datatailor'].append(sample['id'])
                loss=0.;error=0.;squared=0.;count=len(tids)-prefix
                target=full['input_ids'][0]
                for lo in range(prefix,len(tids),32):
                    hi=min(lo+32,len(tids));logits=model.lm_head(hidden[:,lo-1:hi-1]).float()[0]
                    truth=target[lo:hi];loss+=F.cross_entropy(logits,truth,reduction='sum').item()
                    prob=logits.softmax(-1);e=(prob.square().sum(-1)-2*prob.gather(1,truth[:,None])[:,0]+1).clamp_min(0)
                    error+=e.sqrt().sum().item();squared+=e.sum().item()
                report.update(nll=loss/count,perplexity=math.exp(min(loss/count,700)),
                    el2n_mean_token=error/count,el2n_sequence_norm=math.sqrt(squared),state='passed')
                del hidden,all_hidden,s,q,positive,logits,prob,e
        except Exception as exc:
            import traceback;traceback.print_exc();report.update(state='failed',error=type(exc).__name__+': '+str(exc))
        report['seconds']=time.time()-tick;results.append(report);print(json.dumps(report),flush=True)
        atomic_json(OUT/'features_status.json',dict(state='running',results=results))
        torch.cuda.empty_cache()
    for key in features:
        if features[key]:np.savez_compressed(OUT/(key+'_features.npz'),ids=ids[key],features=np.stack(features[key]))
    summary=dict(state='completed',scope='Qwen3VL_adapted_real_data_smoke_only',results=results,
        extraction_counts={k:len(v) for k,v in ids.items()},seconds=time.time()-start,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        el2n_definition='mean over supervised tokens of L2(probability-one_hot), matching official COINCIDE baseline',
        feature_boundary='PRISM/Scal: decoder1 output before deepstack addition; DataTailor: decoder36 output before final RMSNorm',
        datatailor_caveat='Base-model features for smoke; official extraction is embedded in its training loop; no warmup trajectory claim')
    atomic_json(OUT/'features_status.json',summary)
    assert all(r['state']=='passed' for r in results), 'Inspect per-row failures'

if __name__=='__main__':main()
