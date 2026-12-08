"""Frozen Qwen answer PPL with length bucketing, batch tuning and resumable scores."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
from collections import deque
import threading
import sqlite3
import shutil
import time
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration

from contract import processor, QWEN
from ppl_data import read,write,sha_file,shards,pool,get_shard,prepare

BUDGETS=(6144,12288,24576,40960,65536)
WINDOW=96

def event(name,values):
    with (Path('logs')/name).open('a') as f:
        f.write(json.dumps(values)+'\n')

def batches(items,budget):
    group=[]
    for item in items:
        if group and (len(group)+1)*item[3]>budget:
            yield group
            group=[]
        group.append(item)
    if group:yield group

def encode(group,proc):
    x=proc(text=[v[4] for v in group],images=[v[5] for v in group],padding=True,return_tensors='pt')
    grid=(x.image_grid_thw.prod(-1)//proc.image_processor.merge_size**2).tolist()
    assert grid==[v[-1] for v in group]
    assert x.attention_mask.sum(1).tolist()==[v[3] for v in group]
    assert (x.input_ids==proc.image_token_id).sum(1).tolist()==grid
    assert proc.tokenizer.padding_side=='right'
    for b,v in enumerate(group):
        assert x.input_ids[b,v[3]-2].item()==proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    return x

@torch.inference_mode()
def evaluate(net,group,x):
    device_inputs={name:tensor.to('cuda') for name,tensor in x.items()}
    h=net.model(**device_inputs,use_cache=False).last_hidden_state
    hs=[];ys=[];sizes=[]
    for b,v in enumerate(group):
        n,seq=v[2:4];end=seq-1;start=end-n
        hs.append(h[b,start-1:end-1]);ys.append(device_inputs['input_ids'][b,start:end]);sizes.append(n)
    joined=torch.cat(hs);labels=torch.cat(ys)
    del hs,h
    losses=[]
    for hidden,target in zip(joined.split(512),labels.split(512),strict=True):
        logits=net.lm_head(hidden).float()
        losses.append(F.cross_entropy(logits,target,reduction='none'))
        del logits
    means=torch.stack([piece.double().mean() for piece in torch.cat(losses).split(sizes)]).tolist()
    assert all(math.isfinite(v) for v in means)
    return means

def safe_score(net,proc,group,x):
    try:
        values=evaluate(net,group,x)
        return values
    except torch.OutOfMemoryError:
        if len(group)==1:raise
    torch.cuda.empty_cache()
    event('score_splits.jsonl',dict(time=time.time(),rows=len(group),length=group[-1][3]))
    mid=len(group)//2
    return [val for part in (group[:mid],group[mid:]) for val in safe_score(net,proc,part,encode(part,proc))]

def calibrate(net,proc,k,group):
    rows=sorted(group,key=lambda v:v[3])
    smoke=Path('logs/score_smoke.json')
    small=next((v for v in rows if v[3]<=2048),None)
    if not smoke.exists() and small is not None and len(rows)>=2:
        pair=[small,next(v for v in rows if v[1]!=small[1])]
        together=evaluate(net,pair,encode(pair,proc))
        single=[evaluate(net,[v],encode([v],proc))[0] for v in pair]
        x=encode([small],proc).to('cuda');labels=torch.full_like(x.input_ids,-100)
        end=small[3]-1;labels[0,end-small[2]:end]=x.input_ids[0,end-small[2]:end]
        with torch.inference_mode():ref=net(**x,labels=labels,use_cache=False).loss.item()
        if max(abs(a-b) for a,b in zip(together,single))>0.035 or abs(single[0]-ref)>0.01:
            raise ValueError(('per-sample NLL check',together,single,ref))
        write(smoke,dict(ids=[v[1] for v in pair],batched=together,single=single,transformers_masked_loss=ref))
    trials=[];shapes=set();base_scores=None
    for budget in BUDGETS:
        groups=list(batches(rows,budget));shape=tuple(map(len,groups))
        if shape in shapes:continue
        shapes.add(shape);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();start=time.monotonic()
        try:
            values=[val for batch in groups for val in evaluate(net,batch,encode(batch,proc))]
        except torch.OutOfMemoryError:
            values=None
        if values is None:
            torch.cuda.empty_cache()
            event('autotune.jsonl',dict(shard=k,budget=budget,oom=True))
            break
        dt=time.monotonic()-start
        if base_scores is None:base_scores=values
        delta=max(abs(a-b) for a,b in zip(base_scores,values,strict=True))
        record=dict(shard=k,budget=budget,rows=len(rows),seconds=dt,answer_tok_s=sum(v[2] for v in rows)/dt,
                    rows_s=len(rows)/dt,peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20,
                    max_batch=max(shape),max_nll_delta=delta)
        event('autotune.jsonl',record)
        if delta<=0.035:trials.append(record)
    best=max(trials,key=lambda t:t['answer_tok_s'])['budget'] if trials else BUDGETS[0]
    event('auto_budget.jsonl',dict(shard=k,budget=best,time=time.time()))
    return best

def prepare_window(k,offset,batch,wanted,proc):
    group=[prepare(k,offset+j,batch.slice(j,1).to_pylist()[0],proc) for j in range(batch.num_rows) if offset+j in wanted]
    return sorted(group,key=lambda v:v[3])

def raw_windows(flags,pf,wanted):
    offset=0
    for rg in range(pf.num_row_groups):
        num=pf.metadata.row_group(rg).num_rows
        if not np.any(flags[offset:offset+num]):offset+=num;continue
        for arr in pf.iter_batches(batch_size=WINDOW,row_groups=[rg],use_threads=False):
            if any(i in wanted for i in range(offset,offset+arr.num_rows)):
                yield offset,arr
            offset+=arr.num_rows

def packages(k,flags,pf,wanted,budget):
    local=threading.local()
    def pack(offset,arr):
        if not hasattr(local,'processor'):
            local.processor=processor();local.processor.tokenizer.padding_side='right'
        rows=prepare_window(k,offset,arr,wanted,local.processor)
        return [(group,encode(group,local.processor)) for group in batches(rows,budget)]
    windows=iter(raw_windows(flags,pf,wanted))
    with ThreadPoolExecutor(2) as workers:
        pending=deque()
        def submit():
            nxt=next(windows,None)
            if nxt is not None:pending.append(workers.submit(pack,*nxt))
        submit();submit()
        while pending:
            packed=pending.popleft().result()
            submit()
            yield from packed

def main():
    for f in read('manifests/base.json'):
        if sha_file(Path(QWEN)/f['path'])!=f['sha256']:raise ValueError('base hash '+f['path'])
    consumer_proc=processor();consumer_proc.tokenizer.padding_side='right'
    net=Qwen3VLForConditionalGeneration.from_pretrained(QWEN,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True).eval()
    net.requires_grad_(False)
    db=sqlite3.connect('scores/ppl.sqlite');db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists scores(shard integer,rowidx integer,subset integer,key text unique,n integer,nll real,ppl real,image_sha text,answer_sha text,primary key(shard,rowidx))')
    db.execute('create table if not exists locks(name text primary key,sha text)')
    for p in ['manifests/base.json','manifests/pool.npz','manifests/shards.json','src/score_pool.py','src/ppl_data.py','src/contract.py']:
        h=sha_file(p);db.execute('insert or ignore into locks values(?,?)',(p,h))
        assert db.execute('select sha from locks where name=?',(p,)).fetchone()==(h,)
    db.commit()
    total=db.execute('select count(*) from scores').fetchone()[0]
    shard_order=[4,*[i for i in range(len(shards)) if i!=4]]
    shard_order=[i for i in shard_order if np.count_nonzero(pool[str(i)])>
                 db.execute('select count(*) from scores where shard=?',(i,)).fetchone()[0]]
    downloader=ThreadPoolExecutor(1)
    future_shard=None
    for number,k in enumerate(shard_order):
        flags=pool[str(k)]
        wanted=set(np.flatnonzero(flags).tolist())
        wanted.difference_update(i for i, in db.execute('select rowidx from scores where shard=?',(k,)))
        if not wanted:continue
        p=future_shard.result() if future_shard is not None else get_shard(k,shards[k])
        future_shard=None
        if number+1<len(shard_order):
            next_k=shard_order[number+1]
            if shutil.disk_usage(p.parent).free>shards[next_k]['size']+2*2**30:
                future_shard=downloader.submit(get_shard,next_k,shards[next_k])
        pf=pq.ParquetFile(p);assert pf.metadata.num_rows==len(flags)
        settings=Path('logs')/f'budget_{k}.json'
        if not settings.exists():
            sample=[];offset=0
            for batch in pf.iter_batches(batch_size=WINDOW,use_threads=False):
                sample.extend(prepare_window(k,offset,batch,wanted,consumer_proc));offset+=batch.num_rows
                if len(sample)>=WINDOW:break
            write(settings,dict(budget=calibrate(net,consumer_proc,k,sample[:WINDOW])))
            del sample
        budget=read(settings)['budget']
        packs=iter(packages(k,flags,pf,wanted,budget))
        start=time.monotonic();nt=nr=0;last=start;cpu_wait=0.0
        while True:
            t0=time.monotonic()
            ready=next(packs,None)
            if ready is None:break
            cpu_wait+=time.monotonic()-t0
            group,x=ready
            vals=safe_score(net,consumer_proc,group,x)
            with db:
                for v,val in zip(group,vals,strict=True):
                    db.execute('insert into scores values(?,?,?,?,?,?,?,?,?)',(k,v[0],int(flags[v[0]]),v[1],v[2],val,math.exp(val),v[6],v[7]))
            total+=len(group);nr+=len(group);nt+=sum(v[2] for v in group)
            now=time.monotonic()
            if now-last>=15 or nr==len(group):
                write('logs/score_progress.json',dict(shard=k,total=total,rows_this_run=nr,answer_tokens=nt,elapsed=now-start,cpu_wait_s=cpu_wait,time=time.time(),budget=budget))
                last=now
        assert db.execute('select count(*) from scores where shard=?',(k,)).fetchone()[0]==int(np.count_nonzero(flags))
        p.unlink()
    downloader.shutdown()
    totals=dict(db.execute('select subset,count(*) from scores group by subset'))
    assert totals=={1:1977834,2:64}
    write('scores/complete.json',dict(train=totals[1],dev=totals[2]))
if __name__=='__main__':main()
