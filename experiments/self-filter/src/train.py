import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3VLForConditionalGeneration, get_cosine_schedule_with_warmup

from contract import QWEN, inputs, processor
from public_data import atomic,jbytes,sha
from filtering import rows,feature_path


def initialize(adapter=None,base_only=False):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
    base=Qwen3VLForConditionalGeneration.from_pretrained(QWEN,dtype=torch.bfloat16,attn_implementation="sdpa",
              device_map={"":"cuda:0"},local_files_only=True)
    base.config.use_cache=False
    if base_only:
        return base,base
    if adapter:
        model=PeftModel.from_pretrained(base,adapter,is_trainable=False)
    else:
        matcher=r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=matcher,
                            bias="none",task_type="CAUSAL_LM"))
        names=[k for k,v in model.named_parameters() if v.requires_grad]
        if len(names)!=36*7*2 or any(".language_model.layers." not in k or "lora_" not in k for k in names):
            raise ValueError(("LoRA target check",len(names),names[:3]))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    return model,base


def tensor_digest(t):
    return sha(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def fingerprint(model):
    return sha(jbytes([(k,tensor_digest(v)) for k,v in get_peft_model_state_dict(model).items()]))


def loss_sum(row,base,p):
    sample=inputs(row,p,"cuda")
    hidden=base.model(**sample,use_cache=False,return_dict=True).last_hidden_state[0]
    start=row["gt_start"]; count=row["gt_tokens"]
    h=hidden[start-1:start-1+count]
    targets=sample.input_ids[0,start:start+count]
    if len(h)!=count or targets[-1].item()!=p.tokenizer.convert_tokens_to_ids("<|im_end|>"):raise ValueError("label boundary")
    def ce(hh,tt):
        return F.cross_entropy(base.lm_head(hh).float(),tt,reduction="sum")
    losses=[]
    for hh,tt in zip(h.split(128),targets.split(128)):
        losses.append(checkpoint(ce,hh,tt,use_reentrant=False) if torch.is_grad_enabled() else ce(hh,tt))
    return torch.stack(losses).sum()


@torch.no_grad()
def probe(row,base,p):
    sample=inputs(row,p,"cuda",generation=True)
    logits=base(**sample,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    opt=base.generate(**sample,max_new_tokens=8,do_sample=False,use_cache=True)
    ids=opt[0,sample.input_ids.shape[1]:].tolist()
    return {"record_key":row["record_key"],"tokens":ids,"text":p.tokenizer.decode(ids),
            "last_logits_sample":logits[:32].tolist(),"logit_argmax":int(logits.argmax())}


def minibatches(records,steps):
    rng=random.Random(42); order=[]
    while len(order)<steps*16:
        sequential=list(records)
        rng.shuffle(sequential);order.extend(sequential)
    return [order[i:i+16] for i in range(0,16*steps,16)]


def save_torch(p,obj):
    tmp=p.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(p)


def train(pool,n,phase):
    t0=time.monotonic()
    all_rows=rows(pool,n)
    d=Path(f"adapters/{pool}/{n}/{phase}")
    d.mkdir(parents=True,exist_ok=True)
    if phase=="joint":
        records=[r for r in all_rows if not r["support_reason"]]
        # Published 3-epoch ranker on the 1k candidate frame. 40 is a chain smoke.
        steps=3 if n==40 else math.ceil(3*len(records)/16)
        lr=2e-5
        selector=None
    else:
        selector=json.loads(Path(f"selected_ids/{pool}_{n}.json").read_bytes())["selected"]
        mapping={r["record_key"]:r for r in all_rows}
        records=[mapping[k] for k in selector]
        steps=3 if n==40 else 10
        lr=1e-4
    cfg={"pool":pool,"n":n,"mode":phase,"updates":steps,"lr":lr,"schedule":"cosine","warmup_ratio":0.03,
         "weight_decay":0.0,"max_grad_norm":1.0,"microbatch":1,"effective_batch":16,"seed":42,
         "manifest":sha(Path(f"manifests/{pool}/{n}.jsonl").read_bytes()),"selected":selector,
         "model_lock":sha(Path("public/models.lock.json").read_bytes()),"implementation":sha(Path(__file__).read_bytes())}
    identity=sha(jbytes(cfg))
    if (d/"done.json").exists():
        if json.loads((d/"done.json").read_bytes())["identity"]!=identity:raise ValueError("completed run config differs")
        print("already complete",d);return
    atomic(d/"config.json",jbytes(cfg))
    p=processor()
    model,base=initialize()
    init=fingerprint(model)
    model.train()
    trainable=[v for v in model.parameters() if v.requires_grad]
    scorer=torch.nn.Linear(1536,1,bias=False,device="cuda",dtype=torch.float32)
    torch.nn.init.normal_(scorer.weight,std=0.02)
    scorer_init=scorer.weight.detach().cpu().clone()
    params=trainable+([scorer.weight] if phase=="joint" else [])
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.0)
    sched=get_cosine_schedule_with_warmup(opt,math.ceil(steps*0.03),steps)
    state=d/"resume.pt"; history=[]
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        if ck["identity"]!=identity:raise ValueError("resume configuration mismatch")
        set_peft_model_state_dict(model,ck["adapter"])
        scorer.load_state_dict(ck["scorer"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["gpu_rng"]);history=ck["history"]
        print("resumed",len(history),flush=True)
    B=minibatches(records,steps)
    if not (d/"modules.json").exists():
        atomic(d/"modules.json",jbytes({"trainable":[k for k,v in model.named_parameters() if v.requires_grad],
                "numel":sum(v.numel() for v in trainable),"vision_trainable":sum(v.numel() for v in base.visual.parameters() if v.requires_grad),
                "deepstack_visual_indexes":base.config.vision_config.deepstack_visual_indexes,"scorer_uses_decoder_hook":False}))
    for step in range(len(history),steps):
        batch=B[step];total=sum(r["gt_tokens"] for r in batch)
        if phase=="joint":
            feats=torch.tensor(np.stack([np.load(feature_path(r))["feature"] for r in batch]),device="cuda")
            weights=scorer(feats).reshape(-1).softmax(0)*len(batch)
        else:weights=torch.ones(len(batch),device="cuda")
        sums=[]
        for i,r in enumerate(batch):
            value=loss_sum(r,base,p)
            (value*(weights[i].detach()/total)).backward()
            sums.append(value.detach())
        sums=torch.stack(sums)
        batchloss=(sums*weights).sum()/total
        if phase=="joint":batchloss.backward()
        sgr=float(scorer.weight.grad.norm()) if phase=="joint" else None
        grad=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True).item()
        lr_now=opt.param_groups[0]["lr"]
        opt.step();sched.step();opt.zero_grad(set_to_none=True)
        info={"step":step+1,"loss":float(batchloss.detach()),"gt_tokens":total,"lr":lr_now,"grad_norm":grad,"scorer_grad":sgr,
              "ids":[r["record_key"] for r in batch],"seq_lens":[r["seq_len"] for r in batch],
              "per_sample_loss_sum":sums.tolist(),"weights":weights.detach().tolist()}
        history.append(info)
        save_torch(state,{"identity":identity,"adapter":get_peft_model_state_dict(model),"scorer":scorer.state_dict(),
              "optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"cpu_rng":torch.get_rng_state(),
              "gpu_rng":torch.cuda.get_rng_state(),"history":history})
        atomic(d/"steps.jsonl",b"".join(jbytes(x)+b"\n" for x in history))
        print(pool,n,phase,step+1,steps,info["loss"],grad,sgr,flush=True)
        if os.getenv("SF_TEST_RESUME")=="1" and step==0:
            print("controlled stop after saved optimizer update",flush=True);return
    final=fingerprint(model)
    if init==final:raise AssertionError("LoRA unchanged")
    model.save_pretrained(d/"adapter",safe_serialization=True)
    delta=float((scorer.weight.detach().cpu()-scorer_init).norm()) if phase=="joint" else None
    if phase=="joint":
        if not delta or not any(h["scorer_grad"]>0 for h in history):raise ValueError("score net unchanged")
        save_torch(d/"scorer.pt",scorer.cpu().state_dict())
    model.eval()
    if phase=="sft":atomic(d/"pre_reload_probe.json",jbytes(probe(rows(pool,"dev")[0],base,p)))
    atomic(d/"done.json",jbytes({"identity":identity,"base_init":init,"final_adapter_parameters":final,
          "adapter_sha256":sha((d/"adapter/adapter_model.safetensors").read_bytes()),"scorer_delta_l2":delta,
          "steps":steps,"max_seq_len":max(max(x["seq_lens"]) for x in history),"elapsed_process_s":time.monotonic()-t0,
          "peak_cuda_allocated":torch.cuda.max_memory_allocated(),"peak_cuda_reserved":torch.cuda.max_memory_reserved()}))


@torch.inference_mode()
def evaluate(pool,n,mode):
    root=Path(f"adapters/{pool}/{n}/sft")
    d=root/"eval" if mode=="adapter" else Path(f"logs/dev_base/{pool}")
    d.mkdir(parents=True,exist_ok=True)
    dev=rows(pool,"dev")
    key=sha(jbytes([sha(Path(f"manifests/{pool}/dev.jsonl").read_bytes()),sha(Path("public/models.lock.json").read_bytes()),
                    sha((root/"adapter/adapter_model.safetensors").read_bytes()) if mode=="adapter" else "base"]))
    if (d/"summary.json").exists() and json.loads((d/"summary.json").read_bytes()).get("identity")==key:return
    model,base=initialize(root/"adapter" if mode=="adapter" else None,base_only=(mode=="base"))
    model.eval();p=processor()
    if mode=="adapter":
        v=probe(dev[0],base,p); before=json.loads((root/"pre_reload_probe.json").read_bytes())
        err=max(abs(x-y) for x,y in zip(v["last_logits_sample"],before["last_logits_sample"]))
        if v["tokens"]!=before["tokens"] or err>0.15:raise ValueError(("reload mismatch",err))
        atomic(d/"reload.json",jbytes({"before":before,"after":v,"max_logit_error":err}))
    results=[]
    for r in dev:
        out=d/(r["record_key"]+".json")
        result=json.loads(out.read_bytes()) if out.exists() else {}
        if result.get("identity")!=key:
            result={"identity":key,"record_key":r["record_key"],"gt_tokens":r["gt_tokens"],"nll_sum":float(loss_sum(r,base,p))}
            atomic(out,jbytes(result))
        results.append(result)
    nt=sum(x["gt_tokens"] for x in results)
    atomic(d/"summary.json",jbytes({"identity":key,"dev_n":len(dev),"gt_tokens":nt,"token_nll":sum(x["nll_sum"] for x in results)/nt,
          "peak_cuda_allocated":torch.cuda.max_memory_allocated(),"peak_cuda_reserved":torch.cuda.max_memory_reserved()}))
    print(d,(d/"summary.json").read_text(),flush=True)


if __name__=="__main__":
    import sys
    pool,n,stage=sys.argv[1],int(sys.argv[2]),sys.argv[3]
    if stage in ("joint","sft"):train(pool,n,stage)
    else:evaluate(pool,n,stage)
