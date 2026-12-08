"""Explicit budget adaptation for TIVE; official InstructionGPT-4 model probe."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_smoke_20261104')
REF=Path('/storage/zjs/code/selection_v2/references')

def main():
    torch.set_num_threads(4);results={};rng=np.random.default_rng(42)
    for dataset in ['janus','vinci']:
        work=OUT/('influence_'+dataset);samples=json.loads((work/'train.json').read_text());n=len(samples);budget=int(.1*n)
        norms=np.array(json.loads((work/'output_norm_0.json').read_text()))
        grads=torch.load(work/'projected_gradients.pt',weights_only=True)[:n];grads=torch.nn.functional.normalize(grads,dim=1)
        names=sorted({s['dataset'] for s in samples});indices={t:np.array([i for i,s in enumerate(samples) if s['dataset']==t]) for t in names}
        weights=np.array([norms[indices[t]].mean() for t in names]);raw=budget*weights/weights.sum();quotas=np.floor(raw).astype(int)
        for i in np.argsort(-(raw-quotas),kind='stable')[:budget-int(quotas.sum())]:quotas[i]+=1
        selected=[]
        for task,q in zip(names,quotas):
            idx=indices[task];g=grads[idx];score=(g@g.T).mean(1)
            probs=(.001*score).softmax(0).numpy();probs/=probs.sum()
            assert q<=len(idx)
            chosen=rng.choice(idx,size=int(q),replace=False,p=probs);selected.extend(samples[i]['id'] for i in chosen)
        assert len(selected)==budget and len(set(selected))==budget
        results[dataset]=dict(state='passed_explicit_budget_variant',selected_ids=selected,budget=budget,
            label='TIVE-Qwen3-dim256-ExactBudget',
            change='largest remainder instead of independent floor; original mean-gradient-norm task weights and softmax(influence*.001) sampling preserved',
            caveat='dim256 and one-step small warmup are feasibility settings, not final8192 or published results')
        atomic_json(work/'tive_exact_budget.json',results[dataset])
    atomic_json(OUT/'tive_budget_guard_status.json',dict(state='completed',datasets=results))
    folder=REF/'InstructionGPT-4/selector';spec=importlib.util.spec_from_file_location('official_instruction_selector',folder/'model/models.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.Selector(feat_size={'ins_embed_size':4,'image_feat_size':6,'text_feat_size':6},nhead=4,layer_num=2,residual=0,concat=0)
    checkpoint=folder/'ckpt/nhead4_res0_LayerNum2_featsize6_epoch20/best_model.pth'
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));model.eval()
    raw=json.loads((folder/'dataset/scores.json').read_text());count=8
    indicators=torch.stack([torch.tensor(raw[key][:count],dtype=torch.float32)*factor
        for key,factor in [('clip',1),('reward',10),('length',10),('gpt',1)]],dim=1).unsqueeze(1)
    image=torch.load(folder/'dataset/all_image_matrix.pt',map_location='cpu',weights_only=True)[:count].unsqueeze(1)
    text=torch.load(folder/'dataset/all_text_matrix.pt',map_location='cpu',weights_only=True)[:count].unsqueeze(1)
    with torch.no_grad():output=model(instruction_logits=indicators,image_feats=image,text_feats=text)['scores']
    assert output.shape==(8,1,1) and torch.isfinite(output).all()
    atomic_json(OUT/'instructiongpt4_status.json',dict(state='official_pretrained_selector_forward_passed_on_bundled_original_features',
        scores=output.flatten().tolist(),feature_rows=count,checkpoint=str(checkpoint),
        source='official bundled cc_sbu_align features; NOT Janus or Vinci',
        janus_vinci_end_to_end='blocked_missing_target_quality_labels_and_external_indicators',
        requirements=['CLIP, ImageReward, GPT quality indicators for target code corpus',
            'target-model/downstream quality labels from subset-training experiments to retrain selector; official30-subset recipe',
            'same new dev-only evaluation protocol; no test-based quality labels'],
        no_external_api_called=True,no_missing_scores_fabricated=True))

if __name__=='__main__':main()
