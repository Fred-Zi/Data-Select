"""Bounded Qwen3/LoRA TIVE and ICONS gradient-pipeline adaptation smoke.

Uses official TRAK Rademacher projection at smoke dim256, actual frozen dev
examples for ICONS, and original influence/consensus code. No test data read.
"""
import ast
import gc
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sqlite3
import sys
import time
import numpy as np
import torch
from peft import LoraConfig,get_peft_model
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from adapter import decode_image
from baseline_smoke_features_20261104 import OUT,MODEL
from baseline_smoke_self_filter_20261104 import token_loss
from image_budget import configure
from native_train_data import NativeRows,SPLIT
from runtime import atomic_json

sys.path.insert(0,str(OUT/'vendor'))
from trak.projectors import BasicProjector,ProjectionType
REF=Path('/storage/zjs/code/selection_v2/references')

def prepare_dev(dataset,train):
    reader=NativeRows(OUT/(dataset+'_native_manifest.json'));db=reader.db;result=[]
    for task in sorted({s['task'] for s in train}):
        row=db.execute('SELECT id,record_key,source,row_index,full_tokens,prefill_tokens,group_id,image_count '
            "FROM samples WHERE dataset=? AND task=? AND split='dev' AND training_eligible=1 "
            'AND full_tokens<=4096 ORDER BY full_tokens,id LIMIT 1',(dataset,task)).fetchone()
        assert row, (dataset,task,'No frozen dev candidate')
        sid,key,source,index,full,pre,group,count=row
        assert group not in {s['group_id'] for s in train}
        raw=reader._read(source,index,dataset)
        messages=raw['messages'] if dataset=='janus' else [dict(role='user',content=raw['user_content']),dict(role='assistant',content=raw['assistant_content'])]
        images=raw.get('images') or [] if dataset=='janus' else [raw['image']]
        assert len(images)==count
        paths=[]
        for i,img in enumerate(images):
            path=OUT/'images'/f'dev_{sid}_{i}.png';decode_image(img).save(path);paths.append(str(path))
        result.append(dict(id=sid,key=key,dataset=dataset,task=task,messages=messages,images=paths,
            frozen_full_tokens=full,frozen_prefill_tokens=pre,group_id=group,split='dev'))
    return result

def load(file,name):
    spec=importlib.util.spec_from_file_location(name,file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    torch.set_num_threads(4);torch.manual_seed(42);started=time.time()
    manifest=json.loads((OUT/'manifest.json').read_text());samples=manifest['examples'];np.random.seed(42)
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={'':'cuda'},
        attn_implementation='sdpa',local_files_only=True)
    base.requires_grad_(False)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
        target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});base.train()
    params=[p for p in model.parameters() if p.requires_grad];dimension=sum(p.numel() for p in params)
    projector=BasicProjector(grad_dim=dimension,proj_dim=256,seed=0,proj_type=ProjectionType.rademacher,
        device=torch.device('cuda'),dtype=torch.bfloat16,block_size=16)
    allresults={}
    for dataset in ['janus','vinci']:
        train=[s for s in samples if s['dataset']==dataset];dev=prepare_dev(dataset,train)
        assert {s['id'] for s in train}.isdisjoint({s['id'] for s in dev})
        work=OUT/('influence_'+dataset);work.mkdir(exist_ok=True)
        atomic_json(work/'dev_manifest.json',dict(examples=dev,scope='frozen dev only; never test'))
        # Reset independent pool adapters and optimizer state.
        for name,p in model.named_parameters():
            if 'lora_A' in name:torch.nn.init.kaiming_uniform_(p,a=5**.5)
            elif 'lora_B' in name:torch.nn.init.zeros_(p)
        optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.1,betas=(.9,.95))
        rng=np.random.default_rng(42);warm_indices=rng.choice(len(train),size=max(1,int(np.ceil(.08*len(train)))),replace=False)
        optimizer.zero_grad(set_to_none=True)
        for index in warm_indices:
            summed,count=token_loss(base,processor,train[index]);(summed/count/len(warm_indices)).backward()
        torch.nn.utils.clip_grad_norm_(params,1);optimizer.step();optimizer.zero_grad(set_to_none=True)
        del optimizer,summed;gc.collect();torch.cuda.empty_cache()
        # Dropout is disabled for reproducible per-example gradient probes.
        # Keep decoder training=True so checkpointing remains active, while
        # disabling just Dropout modules for deterministic gradient features.
        base.train()
        for module in base.modules():
            if isinstance(module,torch.nn.Dropout):module.eval()
        vectors=[];norms=[];grad_rows=[]
        for sample in train+dev:
            tick=time.time();model.zero_grad(set_to_none=True)
            summed,count=token_loss(base,processor,sample);loss=summed/count;loss.backward()
            raw=torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in params])
            norm=float(raw.float().norm());assert np.isfinite(norm) and norm>0
            projected=projector.project(raw[None],model_id=0).detach().float().cpu()[0]
            assert torch.isfinite(projected).all() and projected.norm()>0
            vectors.append(projected);norms.append(norm)
            grad_rows.append(dict(id=sample['id'],split=sample['split'],task=sample['task'],nll=float(loss.detach()),norm=norm,seconds=time.time()-tick))
            print(json.dumps(dict(dataset=dataset,**grad_rows[-1])),flush=True)
            atomic_json(work/'gradient_progress.json',dict(state='running',results=grad_rows))
            model.zero_grad(set_to_none=True);del raw,loss,summed;gc.collect()
        bank=torch.stack(vectors);torch.save(bank,work/'projected_gradients.pt');atomic_json(work/'gradient_rows.json',grad_rows)
        torch.save([bank[:len(train)]],work/'output_0');atomic_json(work/'output_norm_0.json',norms[:len(train)])
        atomic_json(work/'train.json',[dict(id=s['id'],dataset=s['task']) for s in train])
        # Only change projection-dimension metadata in the official TIVE selector.
        source=(REF/'TIVE_source_20261104/select_data_TIVE.py').read_text().replace('8192','256')
        selector=work/'select_data_TIVE_dim256.py';selector.write_text(source)
        old_argv=sys.argv.copy();np.random.seed(42)
        try:
            sys.argv=[str(selector),'--chunk_num','1','--data_path',str(work/'train.json'),'--save_path',str(work),
                '--p','.1','--q','.001','--gradient_path',str(work)]
            runpy.run_path(str(selector),run_name='__main__')
        finally:sys.argv=old_argv
        native=json.loads((work/'Tive_q_0.001_p_0.1').read_text())
        # ICONS uses independently held-out frozen dev rows, never candidate rows.
        influence=load(REF/'ICONS/icons/influence_matrix.py','official_icons_influence')
        normalized=torch.nn.functional.normalize(bank,dim=1)
        for i,sample in enumerate(dev):
            task=sample['task'];path=work/'icons_matrices'/task;path.mkdir(parents=True,exist_ok=True)
            values=influence.calculate_influence_score(normalized[:len(train)],normalized[len(train)+i:len(train)+i+1])
            torch.save(values,path/(task+'_influence_score.pt'))
        sys.path.insert(0,str(REF/'ICONS'))
        consensus=load(REF/'ICONS/icons/generalist.py','official_icons_generalist')
        consensus.process_influence_matrices(str(work/'icons_matrices'),str(work/'icons_selected'),str(work/'train.json'),top_percent=10)
        icons=json.loads((work/'icons_selected/vote_selected_data.json').read_text());assert len(icons)==2
        allresults[dataset]=dict(state='adapted_gradient_chain_completed',train=len(train),dev=len(dev),
            warmup_ids=[train[i]['id'] for i in warm_indices],warmup_updates=1,
            native_tive_selected_ids=[s['id'] for s in native],native_tive_budget_pass=len(native)==2,
            icons_selected_ids=[s['id'] for s in icons],projection='official TRAK0.1.3 BasicProjector Rademacher, dim256 seed0 block16',
            gradient_type='SGD gradient of supervised code mean NLL, all text LoRA r16 parameters',
            caveat='smoke projection256 differs from8192; tiny1-step warmup; formal selection not produced; TIVE floor budget preserved')
        atomic_json(OUT/'influence_status.json',dict(state='running',datasets=allresults))
    atomic_json(OUT/'influence_status.json',dict(state='completed',datasets=allresults,seconds=time.time()-started,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,trainable_parameters=dimension,
        no_test_data_used=True,formal_training_untouched=True))

if __name__=='__main__':main()
