"""Compare unchanged and activation-retaining backward passes on identical examples."""
import hashlib
import json
import sys
import statistics
import time
from pathlib import Path

import torch
import worker
import perf_worker


def measure(entry, base, model, params, rng):
    model.zero_grad(set_to_none=True)
    torch.cuda.set_rng_state(rng)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    val = worker.loss(entry, base) / entry[2]
    val.backward()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - t
    peak = torch.cuda.max_memory_allocated() / 2**30
    grad = torch.cat([p.grad.detach().float().view(-1).cpu() for p in params])
    signature = hashlib.sha256(grad.numpy()).hexdigest()
    rng_end = hashlib.sha256(torch.cuda.get_rng_state().numpy()).hexdigest()
    return dict(loss=float(val.detach()), grad_sha=signature, rng_sha=rng_end, seconds=elapsed, peak_gib=peak), grad


def main():
    processor, model, base = worker.init('warm')
    # Nonzero B matrices exercise both LoRA gradient factors. Never write to the live adapter.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'lora_B' in name: p.uniform_(-0.001, 0.001)
    params = [p for p in model.parameters() if p.requires_grad]
    rng = torch.cuda.get_rng_state()
    original = worker.loss
    rows = list(worker.unpack(Path('smoke/trial.pack')))
    trial = [worker.prep(rows[i][1], rows[i][2], processor) for i in (7,10,3)]
    # Include a real upcoming longer example if available.
    packs = sorted(Path('inbox/warm').glob('*.pack'))
    if packs:
        for i,row,blob in worker.unpack(packs[-1]):
            entry=worker.prep(row,blob,processor)
            if 3300 <= entry[0].input_ids.shape[1] <= 4096:
                trial.append(entry)
                break
    cutoff = max(e[0].input_ids.shape[1] for e in trial)
    results={}; expected=[]
    for budget in (0, 32768, 49152, 49152, 32768, 0):
        worker.loss=original
        perf_worker.activate(budget,cutoff)
        stats=[]
        try:
            measure(trial[0],base,model,params,rng)
            for i,e in enumerate(trial):
                stat,grad=measure(e,base,model,params,rng)
                if len(expected)==i: expected.append(grad)
                ref=expected[i]
                stat['grad_rel_l2']=float((grad-ref).norm()/ref.norm())
                stats.append(stat)
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        print(budget, [(round(v['seconds'],3),round(v['peak_gib'],2)) for v in stats], flush=True)
        if budget not in results:
            results[budget]=stats
            for v in stats:
                v['timings']=[v['seconds']]
        else:
            for first, again in zip(results[budget],stats,strict=True):
                first['repeat_loss']=again['loss']
                first['repeat_rng_sha']=again['rng_sha']
                first['grad_rel_l2']=max(first['grad_rel_l2'],again['grad_rel_l2'])
                first['timings'].append(again['seconds'])
                first['seconds']=statistics.mean(first['timings'])
                first['peak_gib']=max(first['peak_gib'],again['peak_gib'])
    baseline=results[0]
    eligible=[]
    for budget,stats in results.items():
        equivalent=all(
            a.get('repeat_rng_sha')==a['rng_sha']==b['rng_sha']==b.get('repeat_rng_sha')
            and max(abs(a[k]-b['loss']) for k in ('loss','repeat_loss'))<=1e-5
            and a['grad_rel_l2']<=min(.007,2*b['grad_rel_l2']+.0003)
            for a,b in zip(stats,baseline) if len(a['timings'])==len(b['timings'])==2)
        speed=sum(x['seconds'] for x in baseline)/sum(x['seconds'] for x in stats)
        if equivalent and all(len(x['timings'])==2 for x in stats+baseline) and speed>=1.04 and max(x['peak_gib'] for x in stats)<36:
            eligible.append((sum(x['seconds'] for x in stats),budget))
    chosen=min(eligible)[1] if eligible else 0
    out={'enabled':bool(chosen),'token_layers':chosen,'max_sequence':cutoff}
    worker.atomic(Path('logs/activation_probe.json'), {'lengths':[e[0].input_ids.shape[1] for e in trial],'results':results,'chosen':out})
    worker.atomic(Path('configs/activation_tuning.json'),out)

def verify_deterministic():
    # Independent numerical test: remove CUDA kernel run-to-run noise while
    # retaining the native attention implementation and the training dropout.
    torch.use_deterministic_algorithms(True)
    tuning=json.loads(Path('logs/activation_probe.json').read_text())
    records=tuning['results']; baseline=records['0']; cap=max(tuning['lengths'])
    valid=[]
    for key,stats in records.items():
        duration=sum(v['seconds'] for v in stats)
        speed=sum(v['seconds'] for v in baseline)/duration
        if speed>=1.04 and max(v['peak_gib'] for v in stats)<36:
            valid.append((duration,int(key)))
    if not valid:
        return
    budget=min(valid)[1]
    processor,model,base=worker.init('warm')
    with torch.no_grad():
        for name,p in model.named_parameters():
            if 'lora_B' in name: p.uniform_(-0.001,0.001)
    params=[p for p in model.parameters() if p.requires_grad]
    rng=torch.cuda.get_rng_state(); original=worker.loss
    rows=list(worker.unpack(Path('smoke/trial.pack')))
    samples=[rows[i] for i in (8,11,2)]
    packs=sorted(Path('inbox/warm').glob('*.pack'))
    if packs:
        for i,row,blob in worker.unpack(packs[-1]):
            entry=worker.prep(row,blob,processor)
            if 3300<=entry[0].input_ids.shape[1]<=cap:
                samples.append((i,row,blob));break
    details=[]
    for i,row,data in samples:
        entry=worker.prep(row,data,processor)
        worker.loss=original;perf_worker.activate(0,cap)
        before,grad=measure(entry,base,model,params,rng)
        worker.loss=original;perf_worker.activate(budget,cap)
        after,new_grad=measure(entry,base,model,params,rng)
        rel=float((new_grad-grad).norm()/grad.norm())
        matched=(abs(before['loss']-after['loss'])<=1e-6 and before['rng_sha']==after['rng_sha'] and rel<=1e-5)
        details.append(dict(id=i,length=entry[0].input_ids.shape[1],before=before,after=after,grad_rel_l2=rel,passed=matched))
        print(i,rel,matched,flush=True)
    enabled=all(d['passed'] for d in details)
    decision=dict(enabled=enabled,token_layers=budget if enabled else 0,max_sequence=cap)
    worker.atomic(Path('logs/deterministic_check.json'),dict(rows=details,chosen=decision))
    worker.atomic(Path('configs/activation_tuning.json'),decision)

if __name__=='__main__':
    if '--verify-deterministic' in sys.argv: verify_deterministic()
    else: main()
