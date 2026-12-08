"""Test the remaining VRAM with larger real token blocks, retaining the faster verified profile."""
from pathlib import Path
import sqlite3
import hashlib
import time
import numpy as np
import torch
import packed_score as engine
from packed_score import ref

driver_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
original_packages=engine.make_packs
def try_profile(k,proc,rows,profile,reference,stage):
    try:
        vals,trial=engine.benchmark(engine.net_model,proc,rows,profile)
    except (torch.OutOfMemoryError,MemoryError):
        trial=None
    if trial is None:
        torch.cuda.empty_cache()
        ref.event('wide_trials.jsonl',dict(shard=k,profile=profile,phase=stage,oom=True))
        return None
    diff=np.abs(np.array(vals)-reference)
    passed=bool(diff.max()<=.035 and diff.mean()<=.003)
    trial.update(shard=k,phase=stage,rows=len(rows),max_delta=float(diff.max()),mean_delta=float(diff.mean()),accepted=passed)
    ref.event('wide_trials.jsonl',trial)
    return trial if passed else None

def validate(k,flags,pf,wanted,budget):
    cfg=Path(f'logs/packed_{k}.json')
    proc=ref.processor();proc.tokenizer.padding_side='right'
    mask=np.zeros_like(flags);mask[list(wanted)]=1
    rows=[]
    for offset,arr in ref.raw_windows(mask,pf,wanted):
        rows.extend(ref.prepare_window(k,offset,arr,wanted,proc))
        if len(rows)>=96:break
    rows=sorted(rows[:96],key=lambda x:x[3])
    if cfg.exists():
        current=ref.read(cfg)
        assert current['revision']==engine.revision
        incumbent=tuple(current['profile'])
    else:
        incumbent=engine.validate(k,rows,budget)
    backup=Path(f'logs/packed_before_wide_{k}.json')
    if not backup.exists():
        ref.write(backup,dict(profile=incumbent,revision=engine.revision))
    previous=('reference',budget,512)
    ctrl,base=engine.benchmark(engine.net_model,proc,rows,previous)
    ref.event('wide_trials.jsonl',dict(base,shard=k,phase='reference',rows=len(rows)))
    if incumbent==previous:
        base_trial=base
    else:
        base_trial=try_profile(k,proc,rows,incumbent,ctrl,'incumbent')
        if base_trial is None:incumbent=previous;base_trial=base
    tested=[]
    for size,chunk in [(98304,8192),(131072,12288),(196608,16384)]:
        profile=('packed',size,chunk)
        trial=try_profile(k,proc,rows,profile,ctrl,'candidate')
        if trial:tested.append((trial['answer_tok_s'],profile))
    winner=incumbent
    if tested:
        _,candidate=max(tested)
        repeat=try_profile(k,proc,rows,candidate,ctrl,'repeat')
        inc_repeat=try_profile(k,proc,rows,incumbent,ctrl,'repeat')
        if (repeat and inc_repeat and max(tested)[0]>=base_trial['answer_tok_s']
            and repeat['answer_tok_s']>=inc_repeat['answer_tok_s']):
            winner=candidate
    receipt=dict(shard=k,previous=incumbent,profile=winner,revision=engine.revision,driver=driver_sha,time=time.time())
    ref.write(cfg,receipt)
    ref.write(f'logs/wide_{k}.json',receipt)

def packages(k,flags,pf,wanted,budget):
    receipt=Path(f'logs/wide_{k}.json')
    if not receipt.exists():
        validate(k,flags,pf,wanted,budget)
    else:
        assert ref.read(receipt)['driver']==driver_sha
    yield from original_packages(k,flags,pf,wanted,budget)

def safe_evaluate(net,g,x):
    if engine.active and engine.active[0]=='packed' and engine.active[2]>2048 and len(g)==1:
        try:return engine.score(net,g,x)
        except torch.OutOfMemoryError:pass
        torch.cuda.empty_cache()
        ref.event('wide_single_fallback.jsonl',dict(key=g[0][1],chunk=2048))
        return engine.packed(net,g,x,2048)
    return engine.score(net,g,x)

if __name__=='__main__':
    engine.original_factory=ref.Qwen3VLForConditionalGeneration.from_pretrained
    ref.Qwen3VLForConditionalGeneration.from_pretrained=engine.capture_factory
    ref.packages=packages
    ref.evaluate=safe_evaluate
    ref.main()
