"""GraNd on the exact same 360 grouped image/code candidates as IG4.

Resolves the unmatched support/modality mix of the earlier 40-row probe.
"""
import gc
import json
import math
from pathlib import Path
import time
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from baseline_smoke_features_20261104 import MODEL
from baseline_smoke_self_filter_20261104 import token_loss
from image_budget import configure
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')


def main():
    torch.set_num_threads(4);torch.manual_seed(42);started=time.time()
    manifest=json.loads((OUT/'instruction_manifest.json').read_text())['datasets']
    samples=[s for data in manifest.values() for s in data['train']]
    assert len(samples)==360 and all(len(s['images'])==1 for s in samples)
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True)
    base.train();base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for module in base.modules():
        if isinstance(module,torch.nn.Dropout):module.eval()
    rows=[]
    for i,sample in enumerate(samples):
        tick=time.time();base.zero_grad(set_to_none=True)
        summed,n=token_loss(base,processor,sample);loss=summed/n
        assert torch.isfinite(loss)
        loss.backward()
        norm2=0.;parameters=0
        for p in base.parameters():
            if p.grad is not None:
                # Chunk the very large embedding gradients to keep temporary norm buffers small.
                g=p.grad.reshape(-1)
                for start in range(0,g.numel(),8*2**20):
                    norm2+=g[start:start+8*2**20].float().square().sum(dtype=torch.float64).item()
                parameters+=p.numel()
        norm=math.sqrt(norm2)
        assert math.isfinite(norm) and norm>0 and parameters==8767123696
        rows.append(dict(id=sample['id'],dataset=sample['dataset'],task=sample['task'],
            nll=float(loss.detach()),norm=norm,parameters_with_gradient=parameters,seconds=time.time()-tick))
        print(json.dumps(dict(done=i+1,total=len(samples),**rows[-1])),flush=True)
        atomic_json(OUT/'grand_matched.json',dict(state='running',results=rows))
        base.zero_grad(set_to_none=True);del summed,loss;gc.collect();torch.cuda.empty_cache()
    selection={}
    for dataset,data in manifest.items():
        pool=[r for r in rows if r['dataset']==dataset]
        budget=int(.1*len(pool));assert budget==18
        selected=sorted(pool,key=lambda r:(-r['norm'],r['id']))[:budget]
        selection[dataset]=dict(candidate_count=len(pool),budget=budget,selected_ids=[r['id'] for r in selected])
    atomic_json(OUT/'grand_matched.json',dict(state='completed',results=rows,selection=selection,
        variant='GraNd-Qwen3-pretrained-single-checkpoint',seconds=time.time()-started,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        contract='Same full-gradient mean-answer NLL norm and same exactly180 image/code candidates per pool as InstructionGPT4 variant; no optimizer updates',
        caveats=['bounded short chart/web cohort only; not full production pool','one pretrained checkpoint, not early-training seed ensemble'],
        no_test_data_used=True,original_training_untouched=True))


if __name__=='__main__':main()
