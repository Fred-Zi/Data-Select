"""Train the actual official IG4 Selector on measured target-data subset labels."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import warnings
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
SOURCE=Path('/storage/zjs/code/selection_v2/references/InstructionGPT-4/selector/model/models.py')


def allocate(labels, budget, scores, ids):
    clusters=sorted(set(labels.tolist()))
    sizes=np.array([(labels==c).sum() for c in clusters])
    raw=budget*sizes/sizes.sum()
    quotas=np.floor(raw).astype(int)
    for j in np.argsort(-(raw-quotas),kind='stable')[:budget-int(quotas.sum())]:
        quotas[j]+=1
    selected=[]
    for c,q in zip(clusters,quotas):
        indices=np.flatnonzero(labels==c).tolist()
        selected.extend(sorted(indices,key=lambda i:(-scores[i],ids[i]))[:q])
    assert len(selected)==budget and len(set(selected))==budget
    return selected,dict(zip(map(str,clusters),map(int,quotas)))


def main():
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('official_instruction_selector',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manifest=json.loads((OUT/'instruction_manifest.json').read_text())['datasets']
    local=torch.load(OUT/'local_quality_features.pt',map_location='cpu',weights_only=True)
    visual=torch.load(OUT/'clip_bigG_features.pt',map_location='cpu',weights_only=True)
    metrics={r['id']:r for r in json.loads((OUT/'metrics.json').read_text())['results']}
    results={}
    for dataset,data in manifest.items():
        torch.manual_seed(42)
        ids=[s['id'] for s in data['train']]
        raw_image=np.stack([visual[sid].numpy() for sid in ids])
        raw_text=np.stack([local[sid]['text'].numpy() for sid in ids])
        # One stable train-only PCA coordinate system; do not refit each subset.
        pi=PCA(n_components=6,svd_solver='full');pt=PCA(n_components=6,svd_solver='full')
        image=pi.fit_transform(raw_image);text=pt.fit_transform(raw_text)
        raw_metrics=np.array([[metrics[sid]['clip_score'],10*metrics[sid]['reward_score'],
            10*metrics[sid]['length_score'],local[sid]['local_judge']] for sid in ids],dtype=np.float32)
        features=np.concatenate([image,text,raw_metrics],axis=1)
        label_data=json.loads((OUT/(dataset+'_quality_labels.json')).read_text())
        assert label_data['state']=='completed'
        trials=label_data['trials']
        subsets=np.array(data['subsets'])
        assert np.array([[ids[i] for i in row] for row in subsets]).tolist()==[r['train_ids'] for r in trials]
        # Freeze split independent of label values. Held-out trials never fit scaling or loss.
        permutation=np.random.default_rng(20261105).permutation(30)
        fitting=permutation[:24];validation=permutation[24:]
        scaler=StandardScaler().fit(features[subsets[fitting]].reshape(-1,16))
        x=torch.from_numpy(scaler.transform(features).astype(np.float32))
        y=np.array([r['label'] for r in trials],dtype=np.float32)
        ym=float(y[fitting].mean());ys=float(y[fitting].std())
        assert ys>1e-8 and np.isfinite(features).all()
        target=torch.from_numpy((y-ym)/ys)
        model=module.Selector(feat_size={'ins_embed_size':4,'image_feat_size':6,'text_feat_size':6},
            nhead=4,layer_num=2,residual=0,concat=0)
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        # Official MultiheadAttention uses batch_first=False. Pass sequence,batch,feature
        # explicitly; otherwise the original script mixes independent training subsets.
        def predict(groups):
            z=x[subsets[groups]].transpose(0,1)
            return model(instruction_logits=z[...,12:],image_feats=z[...,:6],text_feats=z[...,6:12])['scores'].mean(0).flatten()
        history=[]
        model.train()
        with torch.no_grad():
            initial=float(torch.nn.functional.mse_loss(predict(fitting),target[fitting]))
        best_loss=float('inf');best=None
        for epoch in range(20):
            optimizer.zero_grad(set_to_none=True)
            pred=predict(fitting)
            loss=torch.nn.functional.mse_loss(pred,target[fitting])
            assert torch.isfinite(loss)
            loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),10.))
            optimizer.step()
            with torch.no_grad():
                train_loss=float(torch.nn.functional.mse_loss(predict(fitting),target[fitting]))
                val_loss=float(torch.nn.functional.mse_loss(predict(validation),target[validation]))
            history.append(dict(epoch=epoch+1,train_mse_z=train_loss,validation_mse_z=val_loss,gradient_norm=grad))
            # Training loss only chooses checkpoint; validation is report-only.
            if train_loss<best_loss:
                best_loss=train_loss;best=copy.deepcopy(model.state_dict())
        assert best is not None and best_loss<initial
        model.load_state_dict(best);model.eval()
        with torch.no_grad():
            vp=predict(validation).numpy()*ys+ym
            # Score each candidate independently, with no cross-candidate attention.
            z=x.unsqueeze(0)
            scores=(model(instruction_logits=z[...,12:],image_feats=z[...,:6],text_feats=z[...,6:12])['scores'][0,:,0].numpy()*ys+ym)
        assert np.isfinite(scores).all()
        normalized=raw_image/np.maximum(np.linalg.norm(raw_image,axis=1,keepdims=True),1e-12)
        similarity=(normalized@normalized.T+1)/2
        labels=SpectralClustering(n_clusters=10,affinity='precomputed',random_state=42,assign_labels='kmeans').fit_predict(similarity)
        selected,quotas=allocate(labels,int(.1*len(ids)),scores,ids)
        correlations=float(np.corrcoef(vp,y[validation])[0,1]) if np.std(vp)>0 else None
        result=dict(state='completed',variant='InstructionGPT4-Qwen3-LocalJudge-DevNLL',
            candidate_count=len(ids),quality_label_trials=30,selector_fit_trials=fitting.tolist(),
            selector_validation_trials=validation.tolist(),selected_ids=[ids[i] for i in selected],
            budget=len(selected),initial_train_mse_z=initial,best_train_mse_z=best_loss,
            validation_rmse=float(np.sqrt(np.mean((vp-y[validation])**2))),
            validation_constant_baseline_rmse=float(np.sqrt(np.mean((ym-y[validation])**2))),
            validation_pearson=correlations,history=history,cluster_quotas=quotas,
            clustering=dict(n_clusters=10,affinity='precomputed (cosine+1)/2 on normalized CLIP image embeddings',random_state=42),
            label_mean=ym,label_std=ys,validation_true=y[validation].tolist(),validation_predictions=vp.tolist(),
            scores=[dict(id=sid,score=float(v),cluster=int(c)) for sid,v,c in zip(ids,scores,labels)],
            adaptations=['Qwen3 text-only response embeddings replace Llama2; CLIP image encoder remains official bigG',
                'Qwen3 local text-only judge replaces GPT-4; this is NOT original GPT-4 scoring',
                'measured one-update subset-SFT negative code dev NLL replaces VQA accuracy labels',
                '30 disjoint task-balanced subsets of6 instead of K-means++ subsets of114',
                'global train-only PCA6 per modality instead of per-subset PCA; fit-only feature/label standardization',
                'explicit sequence-first attention layout prevents cross-subset mixing in official train.py',
                'largest-remainder exact10% spectral cluster quotas instead of minimum-one/floor and final trim'],
            claims='feasibility on bounded native chart/web cohort only; not full-pool selection or baseline performance evidence')
        result['generalization_baseline_check_passed']=result['validation_rmse']<result['validation_constant_baseline_rmse']
        work=OUT/('instructiongpt4_'+dataset);work.mkdir(exist_ok=True)
        atomic_json(work/'result.json',result)
        atomic_json(work/'selected.json',[data['train'][i] for i in selected])
        torch.save(dict(state_dict=best,feature_mean=torch.from_numpy(scaler.mean_),feature_scale=torch.from_numpy(scaler.scale_),
            image_pca_components=torch.from_numpy(pi.components_),image_pca_mean=torch.from_numpy(pi.mean_),text_pca_components=torch.from_numpy(pt.components_),text_pca_mean=torch.from_numpy(pt.mean_),
            label_mean=ym,label_std=ys),work/'selector.pt')
        results[dataset]={k:result[k] for k in ['state','candidate_count','quality_label_trials','budget','selected_ids','validation_rmse','validation_constant_baseline_rmse','validation_pearson','generalization_baseline_check_passed']}
        print(json.dumps(dict(dataset=dataset,**results[dataset])),flush=True)
    atomic_json(OUT/'instructiongpt4.json',dict(state='adapted_target_data_chain_completed',datasets=results,
        official_selector_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        strict_original_reproduction=False,external_api_calls=0,no_test_data_used=True))


if __name__=='__main__':
    main()
