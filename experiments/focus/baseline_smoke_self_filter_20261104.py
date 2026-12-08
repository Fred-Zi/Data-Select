"""Real CLIP-L/14 + Qwen3-VL LoRA joint weighting smoke, not a trained selector.

Preserves Self-Filter CLIP text construction, 1536-d features, weighted token
loss, difficulty sign, and its unmodified official stage-2 distance filter.
The target architecture and LoRA parameterization are explicit adaptations.
"""
import ast
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import tqdm
from transformers import AutoProcessor,CLIPModel,CLIPProcessor,Qwen3VLForConditionalGeneration
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict
from baseline_smoke_features_20261104 import OUT,MODEL,encode
from image_budget import configure
from runtime import atomic_json

REF=Path('/storage/zjs/code/selection_v2/references/Self-Filter')

def official_function(file,name):
    tree=ast.parse(file.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    namespace=dict(torch=torch,np=np,json=json,os=os,tqdm=tqdm)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),namespace)
    return namespace[name]

def token_loss(base,processor,sample):
    full=encode(processor,sample,True).to('cuda');pre=sample['frozen_prefill_tokens']
    assert full['input_ids'].shape[1]==sample['frozen_full_tokens']
    hidden=base.model(**full,use_cache=False).last_hidden_state
    labels=full['input_ids'][0];loss=0.
    for lo in range(pre,len(labels),32):
        hi=min(lo+32,len(labels));logits=base.lm_head(hidden[:,lo-1:hi-1]).float()[0]
        loss=loss+F.cross_entropy(logits,labels[lo:hi],reduction='sum')
    return loss,len(labels)-pre

def main():
    torch.set_num_threads(4);torch.manual_seed(42);started=time.time()
    samples=json.loads((OUT/'manifest.json').read_text())['examples'];supported=[s for s in samples if len(s['images'])==1]
    clip_path=json.loads((OUT/'clip_download.json').read_text())['path']
    clip=CLIPModel.from_pretrained(clip_path,local_files_only=True).cuda().eval()
    cp=CLIPProcessor.from_pretrained(clip_path,local_files_only=True)
    text_builder=official_function(REF/'data_process/preprocess.py','get_text_instruction')
    feats={};clip_rows=[]
    with torch.inference_mode():
        for sample in supported:
            conv=[dict(value=m['content'],**{'from':'human' if m['role']=='user' else 'gpt'})
                  for m in sample['messages'] if m['role']!='system']
            # The original corpus has no system messages. Preserve native system
            # instructions explicitly in the feature text; never rewrite training rows.
            system=' '.join('SYSTEM: '+m['content'] for m in sample['messages'] if m['role']=='system')
            text=(system+' '+text_builder(conv)).strip()
            text_ids=cp.tokenizer(text,add_special_tokens=True)['input_ids']
            ti=cp(text=text,return_tensors='pt',truncation=True).to('cuda')
            with Image.open(sample['images'][0]) as im:vi=cp(images=im.convert('RGB'),return_tensors='pt').to('cuda')
            t=clip.get_text_features(**ti).pooler_output[0];v=clip.get_image_features(**vi).pooler_output[0]
            t=t/t.norm();v=v/v.norm();feat=torch.cat([v,t]);assert feat.shape==(1536,) and torch.isfinite(feat).all()
            feats[sample['id']]=feat.cpu()
            clip_rows.append(dict(id=sample['id'],clip_text_tokens=len(text_ids),clip_text_truncated=len(text_ids)>77,
                                  system_prefix_adaptation=bool(system)))
    torch.save(feats,OUT/'clip_features_1536.pt');atomic_json(OUT/'clip_feature_status.json',dict(state='completed',count=len(feats),results=clip_rows,
        model='openai/clip-vit-large-patch14',revision='32bd64288804d66eefd0ccbe215aa642df71cc41',
        text_contract='official USER/ASSISTANT plus explicit native SYSTEM prefix adaptation; inherent CLIP77-token truncation, target-model input not truncated'))
    del clip,cp;gc.collect();torch.cuda.empty_cache()
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True)
    # Exact per-example gradient norm of all participating target-model parameters.
    grand=[];base.train();base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for dataset,task in [('janus','python_chart'),('vinci','latex')]:
        sample=next(s for s in supported if s['dataset']==dataset and s['task']==task)
        tick=time.time();base.zero_grad(set_to_none=True)
        summed,count=token_loss(base,processor,sample);loss=summed/count;loss.backward()
        norm2=0.;n_parameters=0
        for p in base.parameters():
            if p.grad is not None:
                norm2+=p.grad.float().square().sum(dtype=torch.float64).item();n_parameters+=p.numel()
        grand.append(dict(id=sample['id'],dataset=dataset,nll=float(loss.detach()),
            full_parameter_gradient_norm=float(norm2**.5),parameters_with_gradient=n_parameters,seconds=time.time()-tick))
        base.zero_grad(set_to_none=True);del loss,summed;gc.collect();torch.cuda.empty_cache()
        atomic_json(OUT/'grand_status.json',dict(state='running',results=grand))
    atomic_json(OUT/'grand_status.json',dict(state='completed',results=grand,
        scope='two-real-examples full participating-parameter gradient smoke; no early-training ensemble or full-pool ranking',
        precision='bf16 forward/backward; float32 squared gradients accumulated float64'))
    base.gradient_checkpointing_disable();base.requires_grad_(False)
    lora=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
        target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'))
    score_net=torch.nn.Linear(1536,1,bias=False,device='cuda',dtype=torch.float32)
    steps=[]
    # Independent adapters/score heads per dataset; no cross-pool training.
    for dataset in ['janus','vinci']:
        for name,param in lora.named_parameters():
            if 'lora_A' in name:torch.nn.init.kaiming_uniform_(param,a=5**.5)
            elif 'lora_B' in name:torch.nn.init.zeros_(param)
        torch.nn.init.kaiming_uniform_(score_net.weight,a=5**.5)
        initial=score_net.weight.detach().clone()
        optimizer=torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad]+list(score_net.parameters()),lr=1e-4,weight_decay=0)
        available=[s for s in supported if s['dataset']==dataset]
        warm=sorted(available,key=lambda s:s['frozen_full_tokens'])[:4]
        for step in range(3):
            batch=[warm[(step*2+j)%4] for j in range(2)]
            optimizer.zero_grad(set_to_none=True);weights=score_net(torch.stack([feats[s['id']] for s in batch]).cuda()).softmax(0).flatten()
            losses=[];counts=[]
            for sample in batch:
                summed,n=token_loss(base,processor,sample);losses.append(summed);counts.append(n)
            loss=2*sum(weights[i]*losses[i] for i in range(2))/sum(counts)
            assert torch.isfinite(loss);loss.backward()
            sg=float(score_net.weight.grad.norm());target_g=float(sum(p.grad.float().square().sum().item() for p in lora.parameters() if p.grad is not None)**.5)
            assert sg>0 and target_g>0
            optimizer.step();steps.append(dict(dataset=dataset,step=step,ids=[s['id'] for s in batch],loss=float(loss.detach()),
                score_net_gradient_norm=sg,lora_gradient_norm=target_g,weights=weights.detach().tolist()))
            print(json.dumps(steps[-1]),flush=True)
            atomic_json(OUT/'self_filter_status.json',dict(state='joint_warmup_running',steps=steps))
            del losses,loss,summed,weights
        delta=float((score_net.weight-initial).norm());assert delta>0
        work=OUT/('self_filter_'+dataset);(work/'data/scores').mkdir(parents=True,exist_ok=True)
        torch.save({str(i):feats[s['id']] for i,s in enumerate(available)},work/'data/scores/llava_clip_feature.pt')
        annotation=[dict(unique_idx=i,id=s['id'],dataset=dataset) for i,s in enumerate(available)]
        atomic_json(work/'annotation.json',annotation)
        with torch.no_grad():difficulty={str(i):-float(score_net(feats[s['id']].cuda())) for i,s in enumerate(available)}
        atomic_json(work/'difficulty.json',difficulty)
        distance_filter=official_function(REF/'self_filter/stage2.py','dist_filter')
        old=os.getcwd()
        try:
            os.chdir(work);distance_filter(str(work/'annotation.json'),difficulty.copy(),max(1,int(.1*len(available))),str(work/'selected.json'),gamma=1,k_nearest=10)
        finally:os.chdir(old)
        atomic_json(work/'state.json',dict(state='passed',native_supported=len(available),selected=len(json.loads((work/'selected.json').read_text())),
            score_weight_change=delta,stage1_updates=3,warmup_ids=[s['id'] for s in warm],
            caveat='Qwen3-VL LoRA adaptation; three updates test gradients only, not converged difficulty or final 10% training set'))
        torch.save(score_net.state_dict(),work/'score_net.pt')
        torch.save(get_peft_model_state_dict(lora),work/'smoke_adapter.pt')
        del optimizer;gc.collect();torch.cuda.empty_cache()
    atomic_json(OUT/'self_filter_status.json',dict(state='completed',steps=steps,seconds=time.time()-started,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,clip_feature_dim=1536,supported=len(supported),
        scope='adapted joint loss + real model updates + unmodified official distance filter, independently per dataset; no quality claim',
        no_external_scoring_calls=True,original_training_checkpoints_untouched=True))

if __name__=='__main__':main()
