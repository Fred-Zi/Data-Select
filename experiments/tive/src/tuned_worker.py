"""Use spare VRAM to reduce recomputation. The original worker owns data, loss, and checkpoints."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import worker

ORIGINAL_LOSS=worker.loss
ORIGINAL_HEAD_CHECKPOINT=worker.checkpoint
ROOT=Path.cwd()
LOG=ROOT/'logs/gpu_tuning'
LOG.mkdir(exist_ok=True,parents=True)

class ActivationPolicy:
    def __init__(self,base,budget):
        self.layers=[m for m in base.modules() if type(m).__name__=='Qwen3VLTextDecoderLayer']
        assert len(self.layers)==36 and all(m.gradient_checkpointing for m in self.layers)
        self.budget=budget
        self.head=False

    def apply(self,entry):
        length=entry[0].input_ids.shape[1]
        self.head=self.budget>0 and length<=3072 and entry[2]<=2048
        available=self.budget-length*2-(5*entry[2] if self.head else 0)
        retain=max(0,min(len(self.layers),available//length)) if length<=8192 else 0
        for i,layer in enumerate(self.layers):layer.gradient_checkpointing=i>=retain
        return retain

    def head_checkpoint(self,fn,*inputs,**kwargs):
        return fn(*inputs) if self.head else ORIGINAL_HEAD_CHECKPOINT(fn,*inputs,**kwargs)

    def loss(self,entry,base):
        self.apply(entry)
        return ORIGINAL_LOSS(entry,base)

class Prefetch:
    """One CPU worker preserves preprocessing order and overlaps it with CUDA work."""
    def __init__(self,processor):
        self.processor=processor
        self.executor=ThreadPoolExecutor(1)
        self.raw_unpack=worker.unpack
        self.raw_prep=worker.prep
        self.pending={}
        self.depth=16

    def unpack(self,path):
        for future in self.pending.values():future.cancel()
        self.pending.clear()
        self.items=list(self.raw_unpack(path))
        self.positions={id(row):i for i,(_,row,_) in enumerate(self.items)}
        self.next_item=0
        return iter(self.items)

    def prep(self,row,blob,processor):
        assert processor is self.processor
        i=self.positions[id(row)]
        self.next_item=max(self.next_item,i)
        while self.next_item<min(i+self.depth,len(self.items)):
            j=self.next_item
            _,r,b=self.items[j]
            self.pending[j]=self.executor.submit(self.raw_prep,r,b,processor)
            self.next_item+=1
        return self.pending.pop(i).result()

def calibrate(stage,path,budget):
    p,model,base=worker.init(stage)
    if stage=='warm':
        state=ROOT/'state/warm.pt'
        if state.exists():
            ck=torch.load(state,map_location='cpu',weights_only=False)
            worker.set_peft_model_state_dict(model,ck['adapter']);del ck
    params=[v for v in model.parameters() if v.requires_grad]
    ptrs={v.untyped_storage().data_ptr() for v in model.parameters()}
    items=list(worker.unpack(path))
    # Span the real length distribution with equal-frequency quantiles.
    prepared=[worker.prep(row,b,p) for _,row,b in items]
    pref=Prefetch(p)
    try:
        for j,(_,row,blob) in enumerate(pref.unpack(path)):
            actual=pref.prep(row,blob,p)
            ref=prepared[j]
            assert actual[1:]==ref[1:] and actual[0].keys()==ref[0].keys()
            assert all(torch.equal(actual[0][k],ref[0][k]) for k in ref[0])
    finally:
        pref.executor.shutdown(wait=True)
    lengths=[e[0].input_ids.shape[1] for e in prepared]
    order=np.argsort(lengths,kind='stable')
    ix=order[np.linspace(0,len(order)-1,min(12,len(order))).round().astype(int)]
    policy=ActivationPolicy(base,budget)
    worker.checkpoint=policy.head_checkpoint
    def backward(e,setting):
        e=(copy.copy(e[0]),e[1],e[2])
        model.zero_grad(set_to_none=True)
        worker.seed()
        policy.budget=setting
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with worker.offload(e,ptrs):
            value=policy.loss(e,base)/e[2]
            value.backward()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        grad=torch.cat([v.grad.detach().reshape(-1) for v in params])
        return float(value.detach()),grad,elapsed,peak,torch.cuda.get_rng_state()
    # Prime CUDA before timing; no optimizer updates are performed.
    backward(prepared[ix[0]],0)
    backward(prepared[ix[0]],budget)
    rows=[]
    for k,j in enumerate(ix):
        a,b=(0,budget) if k%2==0 else (budget,0)
        av,ag,at,am,ar=backward(prepared[j],a)
        bv,bg,bt,bm,br=backward(prepared[j],b)
        equal=torch.equal(ag,bg)
        base_grad=ag if a==0 else bg
        scale=max(base_grad.norm().item(),1e-20)
        relative=(ag-bg).norm().item()/scale
        noise=0.
        deterministic_equal=equal
        rng_equal=torch.equal(ar,br)
        if not equal:
            rv,rg,_,_,rr=backward(prepared[j],0)
            noise=(rg-base_grad).norm().item()/scale
            rng_equal=rng_equal and torch.equal(ar,rr)
            del rg
            torch.use_deterministic_algorithms(True)
            try:
                dv,dg,_,_,dr=backward(prepared[j],0)
                fv,fg,_,_,fr=backward(prepared[j],budget)
                deterministic_equal=dv==fv and torch.equal(dg,fg) and torch.equal(dr,fr)
                del dg,fg
            finally:
                torch.use_deterministic_algorithms(False)
        verified=(av==bv and rng_equal and deterministic_equal and
                  (equal or relative<=min(.005,2.5*noise)))
        output=dict(relative_gradient_error=relative,original_repeat_error=noise,
                    deterministic_equal=deterministic_equal,rng_equal=rng_equal,verified=verified,id=int(items[j][0]),tokens=lengths[j],gt=prepared[j][2],loss_equal=av==bv,
                    grads_equal=equal,base_s=at if a==0 else bt,fast_s=bt if a==0 else at,
                    base_peak_mib=(am if a==0 else bm)/2**20,fast_peak_mib=(bm if a==0 else am)/2**20)
        rows.append(output);del ag,bg
        print('calibration',stage,output,flush=True)
    ratio=sum(v['base_s'] for v in rows)/sum(v['fast_s'] for v in rows)
    ok=all(v['verified'] for v in rows) and ratio>=1.02
    worker.atomic(LOG/(stage+'.json'),dict(stage=stage,trials=rows,speed_ratio=ratio,active=ok,
            prefetch_verified_rows=len(items),budget=budget,worker_sha=worker.sha(Path(worker.__file__)),policy_sha=worker.sha(Path(__file__)),at=time.time()))

def run(stage):
    profile=json.loads((LOG/(stage+'.json')).read_bytes())
    assert profile['worker_sha']==worker.sha(Path(worker.__file__)) and profile['policy_sha']==worker.sha(Path(__file__))
    origin_init=worker.init
    def init(s):
        p,m,b=origin_init(s)
        if profile['active']:
            policy=ActivationPolicy(b,profile['budget'])
            worker.loss=policy.loss
            worker.checkpoint=policy.head_checkpoint
        prefetch=Prefetch(p)
        worker.prep=prefetch.prep
        worker.unpack=prefetch.unpack
        return p,m,b
    worker.init=init
    try:worker.main(stage)
    except torch.OutOfMemoryError:
        worker.atomic(LOG/(stage+'.oom.json'),dict(at=time.time(),action='resume original worker from committed state'))
        os.execv(sys.executable,[sys.executable,'-u',worker.__file__,stage])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['warm','features','final'])
    parser.add_argument('--calibrate',type=Path)
    parser.add_argument('--budget',type=int,default=54000)
    args=parser.parse_args()
    if args.calibrate:calibrate(args.stage,args.calibrate,args.budget)
    else:run(args.stage)
