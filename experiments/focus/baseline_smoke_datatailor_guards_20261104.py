"""Explicit DataTailor numeric/budget variant; preserve raw official failures."""
import json
from pathlib import Path
import numpy as np
import torch
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_smoke_20261104')

def main():
    results={}
    for dataset in ['janus','vinci']:
        work=OUT/('datatailor_'+dataset)
        samples=json.loads((work/'llava_v1_5_mix665k.json').read_text());n=len(samples);budget=int(.1*n)
        original=json.loads((OUT/'manifest.json').read_text())['examples'];meta={s['id']:s for s in original}
        tasks=np.array([meta[s['id']]['task'] for s in samples])
        labels=torch.cat(torch.load(work/'labels_pred.pt',weights_only=True)).numpy()
        uniqueness=torch.load(work/'uniqueness.pt',weights_only=True).numpy().copy()
        features=torch.load(work/'total_global_llava665k_hidden_state.pt',weights_only=True)
        degenerate=np.zeros(n,dtype=bool)
        for label in np.unique(labels):
            idx=np.flatnonzero(labels==label)
            # Includes singleton and exact-duplicate clusters. Only zero total
            # within-cluster distance has a documented neutral extension.
            if torch.cdist(features[idx].double(),features[idx].double()).sum()==0:
                degenerate[idx]=True
        repaired=int(np.sum(degenerate&~np.isfinite(uniqueness)));uniqueness[degenerate]=0.
        assert np.isfinite(uniqueness).all(), 'Non-degenerate failure requires investigation'
        info=torch.load(work/'informativeness.pt',weights_only=True).numpy()
        tau=torch.load(work/'tau.pt',weights_only=True).numpy()
        rep=torch.load(work/'representativeness.pt',weights_only=True).numpy();assert np.isfinite(rep).all()
        names=sorted(set(tasks));weights=np.array([np.sum(tasks==t)*tau[tasks==t].mean()**2 for t in names])
        raw=budget*weights/weights.sum();quotas=np.floor(raw).astype(int)
        for i in np.argsort(-(raw-quotas),kind='stable')[:budget-int(quotas.sum())]:quotas[i]+=1
        output=[];detail=[]
        for task,q in zip(names,quotas):
            idx=np.flatnonzero(tasks==task);assert q<=len(idx)
            rank=lambda a:np.argsort(np.argsort(a))/len(a)
            turns=np.array([len(samples[i]['conversations'])//2 for i in idx])
            # Keep the original conversation count convention, including its
            # system-message floor, as this is a numeric/budget-only diagnostic.
            score=(rank(info[idx])*turns+rank(uniqueness[idx])+rank(rep[idx]))/(turns+2)
            chosen=idx[np.argsort(-score,kind='stable')[:q]];output.extend(samples[i]['id'] for i in chosen)
            detail.append(dict(task=str(task),allocated=int(q),raw_quota=float(raw[names.index(task)])))
        assert len(output)==budget and len(set(output))==budget
        result=dict(state='passed_explicit_numeric_budget_variant',selected_ids=output,total=n,budget=budget,
            zero_dispersion_uniqueness_zero_repairs=repaired,allocations=detail,
            changes=['zero-dispersion (singleton or exact duplicate) within-cluster uniqueness defined as0 instead of0/0',
                     'largest-remainder allocation retains native n_task*mean(tau)^2 weights and exact total10%'],
            label='DataTailor-Qwen3-NumericBudgetGuard',
            caveat='Not an unmodified reproduction; tiny corpus, base features not original training trajectory, no million-scale scalability proof')
        atomic_json(work/'guarded_result.json',result);results[dataset]=result
    atomic_json(OUT/'datatailor_guarded_status.json',dict(state='completed',datasets=results))

if __name__=='__main__':main()
