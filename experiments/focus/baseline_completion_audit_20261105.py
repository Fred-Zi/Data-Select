"""Independent dev audit of selected data versus a predeclared random budget.

One-update feasibility audit only, not a performance comparison benchmark.
"""
import gc
import json
from pathlib import Path
import numpy as np
import torch
from peft import LoraConfig,get_peft_model
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from baseline_smoke_features_20261104 import MODEL
from baseline_smoke_self_filter_20261104 import token_loss
from baseline_completion_quality_20261105 import deterministic_training
from image_budget import configure
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')


def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    manifest=json.loads((OUT/'instruction_manifest.json').read_text())['datasets']
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True)
    base.requires_grad_(False)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
        target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad]
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    def reset():
        with torch.no_grad():
            for name,p in model.named_parameters():
                if p.requires_grad:p.copy_(initial[name])
        model.zero_grad(set_to_none=True)
    def evaluate(rows):
        base.eval();result=[]
        with torch.inference_mode():
            for sample in rows:
                summed,n=token_loss(base,processor,sample)
                result.append(dict(id=sample['id'],nll=float(summed)/n))
        return dict(mean_nll=float(np.mean([r['nll'] for r in result])),rows=result)
    results={}
    for dataset,data in manifest.items():
        by_id={s['id']:s for s in data['train']}
        audit=[s for s in data['dev'] if s['purpose']=='post_selection_audit']
        assert len(audit)==2
        reset();before=evaluate(audit)
        selected=json.loads((OUT/('instructiongpt4_'+dataset)/'result.json').read_text())['selected_ids']
        grand=json.loads((OUT/'grand_matched.json').read_text())['selection'][dataset]['selected_ids']
        random=np.random.default_rng(42).choice([s['id'] for s in data['train']],size=len(selected),replace=False).tolist()
        pool={}
        for name,ids in [('instructiongpt4_adapted',selected),('grand_single_checkpoint',grand),('random_seed42',random)]:
            reset();deterministic_training(base)
            optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.1)
            for sid in ids:
                summed,n=token_loss(base,processor,by_id[sid])
                (summed/n/len(ids)).backward()
            gradient=float(torch.nn.utils.clip_grad_norm_(params,1.))
            assert np.isfinite(gradient) and gradient>0
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            after=evaluate(audit)
            pool[name]=dict(selected_ids=ids,optimizer_updates=1,gradient_norm=gradient,after=after,
                mean_nll_reduction=before['mean_nll']-after['mean_nll'])
            print(json.dumps(dict(dataset=dataset,method=name,**pool[name])),flush=True)
            del optimizer,summed;gc.collect();torch.cuda.empty_cache()
        results[dataset]=dict(before=before,methods=pool,audit_ids=[s['id'] for s in audit])
        atomic_json(OUT/'audit.json',dict(state='running',datasets=results))
    atomic_json(OUT/'audit.json',dict(state='completed',datasets=results,
        scope='two independent frozen dev audit groups per pool, not used for labels or selector fitting; one-update matched-budget SFT only',
        random_seed=42,quality_claim=False,no_test_data_used=True,original_training_untouched=True))


if __name__=='__main__':main()
