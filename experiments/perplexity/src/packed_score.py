"""Compare packed CUDA attention with the locked reference before enabling it per shard."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
import sqlite3
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import score_pool as ref

reference_evaluate=ref.evaluate
reference_packages=ref.packages
reference_calibrate=ref.calibrate
reference_grouping=ref.batches
active=None
net_model=None
bounds=threading.local()
revision=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def flash(module,q,k,v,attention_mask,dropout=0.,scaling=None,**unused):
    cu,maximum=bounds.current
    if q.shape[0]!=1 or dropout or attention_mask is not None:
        raise ValueError('invalid packed attention input')
    a,b,c=[x[0].transpose(0,1).contiguous() for x in (q,k,v)]
    out=torch.ops.aten._flash_attention_forward(a,b,c,cu,cu,maximum,maximum,0.,True,False,scale=scaling)[0]
    return out.unsqueeze(0),None

ALL_ATTENTION_FUNCTIONS.register('ppl_causal_varlen',flash)

@torch.inference_mode()
def packed(net,group,x,chunk):
    lengths=[v[3] for v in group]
    ids=x.input_ids.to('cuda');mask=x.attention_mask.to('cuda');grid=x.image_grid_thw.to('cuda')
    pos,_=net.model.get_rope_index(input_ids=ids,image_grid_thw=grid,attention_mask=mask)
    assert pos.shape==(3,len(group),ids.shape[1])
    coordinates=torch.cat([pos[:,i,:n] for i,n in enumerate(lengths)],dim=1).unsqueeze(1)
    ids=torch.cat([ids[i,:n] for i,n in enumerate(lengths)]).unsqueeze(0)
    offsets=np.cumsum([0,*lengths],dtype=np.int32)
    bounds.current=(torch.from_numpy(offsets).to('cuda'),max(lengths))
    cfg=net.model.language_model.config
    old=cfg._attn_implementation
    try:
        cfg._attn_implementation='ppl_causal_varlen'
        h=net.model(input_ids=ids,position_ids=coordinates,pixel_values=x.pixel_values.to('cuda'),
                    image_grid_thw=grid,use_cache=False).last_hidden_state[0]
    finally:
        cfg._attn_implementation=old
        del bounds.current
    sizes=[v[2] for v in group]
    hs=[];targets=[]
    for off,seq,n in zip(offsets[:-1],lengths,sizes,strict=True):
        end=int(off)+seq-1
        hs.append(h[end-n-1:end-1]);targets.append(ids[0,end-n:end])
    features=torch.cat(hs);labels=torch.cat(targets)
    del hs,h
    losses=[]
    for a,b in zip(features.split(chunk),labels.split(chunk),strict=True):
        logits=net.lm_head(a).float()
        losses.append(F.cross_entropy(logits,b,reduction='none'))
        del logits
    vals=torch.stack([s.double().mean() for s in torch.cat(losses).split(sizes)]).tolist()
    if not all(map(math.isfinite,vals)):raise ArithmeticError('nonfinite packed NLL')
    return vals

def grouping(items,limit):
    count=0;group=[]
    for item in items:
        if group and count+item[3]>limit:
            yield group;group=[];count=0
        group.append(item);count+=item[3]
    if group:yield group

def benchmark(net,proc,rows,option):
    mode,budget,chunk=option
    groupfn=reference_grouping if mode=='reference' else grouping
    # Measure model throughput separately from CPU preparation, as production prefetches inputs.
    inputs=[(g,ref.encode(g,proc)) for g in groupfn(rows,budget)]
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.monotonic()
    vals=[];power_start=time.time()
    for g,x in inputs:
        vals.extend(reference_evaluate(net,g,x) if mode=='reference' else packed(net,g,x,chunk))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    report=dict(mode=mode,budget=budget,chunk=chunk,seconds=elapsed,start_unix=power_start,
                answer_tok_s=sum(r[2] for r in rows)/elapsed,
                peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                largest_batch=max(len(g) for g,_ in inputs))
    return vals,report

def validate(k,rows,base_budget):
    proc=ref.processor();proc.tokenizer.padding_side='right'
    rows=sorted(rows,key=lambda v:v[3])
    reference=('reference',base_budget,512)
    ref_values,base=benchmark(net_model,proc,rows,reference)
    base.update(shard=k,rows=len(rows),test='reference')
    ref.event('packed_trials.jsonl',base)
    # Confirm the reference comparison itself agrees with independent single-row evaluation.
    controls=sorted(set([0,len(rows)//2,len(rows)-1]))
    singles=[reference_evaluate(net_model,[rows[i]],ref.encode([rows[i]],proc))[0] for i in controls]
    assert max(abs(ref_values[i]-s) for i,s in zip(controls,singles))<=0.035
    options=[('packed',b,c) for b,c in [(12288,1024),(24576,2048),(49152,2048),(65536,4096)]]
    candidates=[]
    for option in options:
        try:
            vals,trial=benchmark(net_model,proc,rows,option)
        except torch.OutOfMemoryError:
            trial=None
        if trial is None:
            torch.cuda.empty_cache()
            ref.event('packed_trials.jsonl',dict(shard=k,option=option,oom=True))
            break
        errors=np.abs(np.array(vals)-ref_values)
        check=max(abs(vals[i]-s) for i,s in zip(controls,singles))
        ok=bool(errors.max()<=.035 and errors.mean()<=.003 and check<=.035)
        trial.update(shard=k,rows=len(rows),max_nll_delta=float(errors.max()),mean_nll_delta=float(errors.mean()),single_max_delta=check,accepted=ok)
        ref.event('packed_trials.jsonl',trial)
        if ok:candidates.append((trial['answer_tok_s'],option))
    # Repeat the winner and reference on identical IDs in the opposite order to exclude warmup bias.
    if not candidates:return reference
    _,winner=max(candidates)
    _,repeat=benchmark(net_model,proc,rows,winner)
    _,baseline=benchmark(net_model,proc,rows,reference)
    for trial in (repeat,baseline):ref.event('packed_trials.jsonl',dict(trial,shard=k,test='repeat',rows=len(rows)))
    return winner if repeat['answer_tok_s']>=baseline['answer_tok_s']*1.01 else reference

def score(net,g,x):
    if active is None or active[0]=='reference':return reference_evaluate(net,g,x)
    return packed(net,g,x,active[2])

def make_packs(k,flags,pf,wanted,budget):
    global active
    active=None
    mask=np.zeros_like(flags);mask[list(wanted)]=1
    windows=lambda:ref.raw_windows(mask,pf,wanted)
    settings=Path(f'logs/packed_{k}.json')
    if settings.exists():
        saved=ref.read(settings)
        assert saved['revision']==revision
        chosen=tuple(saved['profile'])
    else:
        proc=ref.processor();proc.tokenizer.padding_side='right'
        rows=[]
        for offset,arr in windows():
            rows.extend(ref.prepare_window(k,offset,arr,wanted,proc))
            if len(rows)>=96:break
        try:
            chosen=validate(k,rows[:96],budget)
        except (RuntimeError,ValueError,AssertionError) as ex:
            ref.event('packed_fallback.jsonl',dict(shard=k,error=repr(ex),time=time.time()))
            chosen=('reference',budget,512)
        del rows
        ref.write(settings,dict(profile=chosen,revision=revision))
    active=chosen
    with sqlite3.connect('scores/ppl.sqlite') as db:
        db.execute('create table if not exists score_profiles(start_rowid integer,shard integer,profile text,revision text,time real)')
        first=db.execute('select coalesce(max(rowid),0)+1 from scores').fetchone()[0]
        db.execute('insert into score_profiles values(?,?,?,?,?)',(first,k,json.dumps(chosen),revision,time.time()))
    ref.event('packed_profiles.jsonl',dict(start_rowid=first,shard=k,profile=chosen,revision=revision,time=time.time()))
    if chosen[0]=='reference':
        yield from reference_packages(k,mask,pf,wanted,chosen[1])
    else:
        local=threading.local()
        def prep(offset,arr):
            if not hasattr(local,'proc'):local.proc=ref.processor();local.proc.tokenizer.padding_side='right'
            group=ref.prepare_window(k,offset,arr,wanted,local.proc)
            return [(g,ref.encode(g,local.proc)) for g in grouping(group,chosen[1])]
        pending=deque();it=iter(windows())
        with ThreadPoolExecutor(2) as cpu:
            def submit():
                v=next(it,None)
                if v is not None:pending.append(cpu.submit(prep,*v))
            submit();submit()
            while pending:
                window=pending.popleft().result()
                submit()
                yield from window
    active=None

def capture_factory(*args,**kw):
    global net_model
    net_model=original_factory(*args,**kw)
    return net_model

if __name__=='__main__':
    original_factory=ref.Qwen3VLForConditionalGeneration.from_pretrained
    ref.Qwen3VLForConditionalGeneration.from_pretrained=capture_factory
    ref.packages=make_packs
    ref.evaluate=score
    ref.main()
