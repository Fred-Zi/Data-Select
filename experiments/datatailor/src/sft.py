import argparse, hashlib, json, math, os, random, resource, time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig,PeftModel,get_peft_model
from features import load_model
from records import load_proc,encode,lines,dumps,write,digest,as_jsonl

def core(net):return net.get_base_model() if isinstance(net,PeftModel) else net
def example(proc,r):
    inp,labels,audit=encode(proc,r)
    assert audit["length"]==r["audit"]["length"]
    return {k:v.to("cuda") for k,v in inp.items()},labels.to("cuda"),audit
def token_loss(net,inp,labels):
    model=core(net)
    hidden=model.model(**inp,use_cache=False).last_hidden_state[0,:-1]
    predicted=labels[0,1:]!=-100
    h=hidden[predicted];y=labels[0,1:][predicted]
    def head_loss(hs,ys):return F.cross_entropy(model.lm_head(hs).float(),ys,reduction="sum")
    vals=[]
    for i in range(0,len(y),128):
        hs,ys=h[i:i+128],y[i:i+128]
        vals.append(checkpoint(head_loss,hs,ys,use_reentrant=False) if torch.is_grad_enabled() else head_loss(hs,ys))
    return torch.stack(vals).sum(),len(y)
@torch.inference_mode()
def test_dev(net,proc,rows,folder):
    net.eval();folder.mkdir(exist_ok=True,parents=True)
    vals=[]
    for r in rows:
        k=r["record_key"];f=folder/(k+".json")
        if f.exists():vals.append(json.loads(f.read_text()));continue
        inp,labels,a=example(proc,r);nll,n=token_loss(net,inp,labels)
        val=dict(record_key=k,nll_sum=float(nll),tokens=n,length=a["length"])
        write(f,dumps(val));vals.append(val)
    nt=sum(i["tokens"] for i in vals)
    return dict(examples=len(vals),tokens=nt,nll=sum(i["nll_sum"] for i in vals)/nt,max_length=max(v["length"] for v in vals))
@torch.inference_mode()
def probe(net,proc,row):
    net.eval();inp,_,a=example(proc,row)
    cut=a["first_label"]
    inp["input_ids"]=inp["input_ids"][:,:cut]
    inp["attention_mask"]=inp["attention_mask"][:,:cut]
    model=core(net)
    logits=model(**inp,logits_to_keep=1,use_cache=False).logits[0,-1].float().cpu()
    gen=model.generate(**inp,max_new_tokens=8,do_sample=False,use_cache=True)
    return {"record_key":row["record_key"],"tokens":gen[0,cut:].cpu().tolist(),"first_step_top8":logits.topk(8).indices.tolist(),"first_step_top8_values":logits.topk(8).values.tolist()}
def run(pool,size,mode):
    t=time.monotonic()
    random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    proc=load_proc()
    rows={r["record_key"]:r for r in lines(f"manifests/{pool}/{size}.jsonl")}
    dev=list(lines(f"manifests/{pool}/dev.jsonl"))
    probe_row=min(dev,key=lambda r:(not bool(r["image_count"]),r["audit"]["length"],r["record_key"]))
    keys=[r["record_key"] for r in lines(f"selected_ids/{pool}-{size}-fixed.jsonl")]
    steps={40:3,1000:10}[size];name=f"{pool}-{size}-fixed"
    logs=Path("logs/sft",name);logs.mkdir(exist_ok=True,parents=True)
    checkpoint_path=Path("artifacts/checkpoints",name+".pt");checkpoint_path.parent.mkdir(exist_ok=True)
    adapter=Path("adapters",name)
    base=load_model()
    contract=digest(dumps([keys,[r["record_key"] for r in dev],size,steps,42,32768,"bfloat16","last-assistant",16,32,0.05,0.0001,"adamw"]))
    if mode=="verify":
        assert json.loads((logs/"trained.json").read_text())["contract"]==contract
        net=PeftModel.from_pretrained(base,str(adapter),is_trainable=False)
        cur=probe(net,proc,probe_row);expected=json.loads((logs/"before-reload.json").read_text())
        assert cur==expected,(cur,expected)
        val=test_dev(net,proc,dev,logs/("dev-adapter-"+digest((adapter/"adapter_model.safetensors").read_bytes())[:12]))
        write(logs/"verified.json",dumps(dict(contract=contract,independent_pid=os.getpid(),probe=cur,dev=val,wall=time.monotonic()-t,peak_cuda=torch.cuda.max_memory_allocated(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
        print("reloaded",name,val,flush=True);return
    if (logs/"trained.json").exists() and (adapter/"adapter_model.safetensors").exists():
        assert json.loads((logs/"trained.json").read_text())["contract"]==contract
        return
    devhash=digest(dumps([r["record_key"] for r in dev]))
    base_metrics=test_dev(base,proc,dev,Path("artifacts/base-dev",pool+"-"+devhash))
    write(logs/"base-dev.json",dumps(base_metrics))
    mods=[n for n,m in base.named_modules() if isinstance(m,torch.nn.Linear) and n.startswith("model.language_model.layers.")]
    assert mods and not any("visual" in n or "merger" in n for n in mods)
    net=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,lora_dropout=0.05,bias="none",target_modules=mods))
    pars=dict((n,p) for n,p in net.named_parameters() if p.requires_grad)
    assert all("lora_" in n and ".language_model.layers." in n for n in pars)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    net.config.use_cache=False
    write(logs/"modules.json",dumps(dict(targets=mods,trainable=sum(p.numel() for p in pars.values()),names=list(pars),base_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")))
    # Compare the shifted, masked loss with the model's native causal loss on a real record.
    short=min(rows.values(),key=lambda r:r["audit"]["length"])
    net.eval()
    with torch.inference_mode():
        inp,y,_=example(proc,short);sm,n=token_loss(net,inp,y)
        ref=net(**inp,labels=y,use_cache=False).loss
        err=abs(float(ref)-float(sm)/n)
        if err>0.015: raise ValueError(("native causal loss",err))
        write(logs/"causal-shift.json",dumps(dict(record_key=short["record_key"],manual=float(sm)/n,native=float(ref),abs_diff=err)))
    del inp,y,ref,sm
    opt=torch.optim.AdamW(pars.values(),lr=1e-4,weight_decay=0.)
    warmup=max(1,math.ceil(steps*.03))
    def multiplier(step):
        if step<warmup:return (step+1)/warmup
        return .5*(1+math.cos(math.pi*(step-warmup)/max(1,steps-warmup)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,multiplier)
    plan=[];rng=random.Random(42)
    while len(plan)<steps*16:
        items=keys[:];rng.shuffle(items);plan.extend(items)
    plan=plan[:steps*16];write(logs/"training-order.json",dumps(plan))
    start=0
    if checkpoint_path.exists():
        saved=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
        assert saved["contract"]==contract
        with torch.no_grad():
            for key,x in saved["weights"].items():pars[key].copy_(x)
        opt.load_state_dict(saved["optimizer"]);sched.load_state_dict(saved["scheduler"])
        torch.random.set_rng_state(saved["cpu_rng"]);torch.cuda.set_rng_state(saved["gpu_rng"])
        if "step_log" in saved and not (logs/f"step-{saved['step']}.json").exists():
            write(logs/f"step-{saved['step']}.json",dumps(saved["step_log"]))
        random.setstate(saved["python_rng"]);start=saved["step"];del saved
        write(logs/f"resume-from-{start}.json",dumps(dict(pid=os.getpid(),restored_optimizer_steps=start,next_sample_offset=start*16,contract=contract)))
        print("restored optimizer, scheduler, RNG and sample position",name,start,flush=True)
    net.train()
    micro_path=checkpoint_path.with_suffix(".micro.pt")
    for step in range(start,steps):
        batch=plan[step*16:(step+1)*16];opt.zero_grad(set_to_none=True)
        b_losses=[];counts=[];maxlen=0
        if micro_path.exists():
            part=torch.load(micro_path,map_location="cpu",weights_only=False)
            assert part["contract"]==contract
            if part["step"]==step:
                for key,value in part["grads"].items():pars[key].grad=value.to(pars[key].device)
                b_losses,counts,maxlen=part["losses"],part["counts"],part["maxlen"]
                torch.random.set_rng_state(part["cpu_rng"]);torch.cuda.set_rng_state(part["gpu_rng"])
                random.setstate(part["python_rng"])
                write(logs/f"resume-micro-{step}.json",dumps(dict(pid=os.getpid(),step=step,cursor=len(counts),contract=contract)))
            del part
        for key in batch[len(counts):]:
            inp,y,a=example(proc,rows[key]);v,n=token_loss(net,inp,y)
            (v/(n*16)).backward();b_losses.append(float(v.detach())/n);counts.append(n);maxlen=max(maxlen,a["length"])
            del inp,y,v
            part=dict(contract=contract,step=step,grads={k:v.grad.detach().cpu() for k,v in pars.items() if v.grad is not None},losses=b_losses,counts=counts,maxlen=maxlen,cpu_rng=torch.random.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate())
            torch.save(part,str(micro_path)+".partial");os.replace(str(micro_path)+".partial",micro_path);del part
        norm=float(torch.nn.utils.clip_grad_norm_(pars.values(),1.))
        if not math.isfinite(norm) or norm<=0:raise ValueError(("gradient",norm))
        p=next(p for n,p in pars.items() if "lora_B" in n)
        before=p.detach().clone();lr=opt.param_groups[0]["lr"];opt.step();sched.step()
        change=float((p.detach()-before).norm());assert change>0
        saved=dict(contract=contract,step=step+1,weights={k:v.detach().cpu() for k,v in pars.items()},optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=torch.random.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate())
        report=dict(step=step+1,ids=batch,example_loss=b_losses,tokens=counts,grad_norm=norm,lr=lr,lora_B_delta=change,max_length=maxlen,loss=sum(b_losses)/16,seconds=time.monotonic()-t,peak_cuda=torch.cuda.max_memory_allocated())
        saved["step_log"]=report
        temp=str(checkpoint_path)+".partial";torch.save(saved,temp);os.replace(temp,checkpoint_path);del saved
        write(logs/f"step-{step+1}.json",dumps(report));print("updated",name,step+1,report["loss"],maxlen,flush=True)
        micro_path.unlink(missing_ok=True)
    opt.zero_grad(set_to_none=True);net.save_pretrained(str(adapter))
    pred=probe(net,proc,probe_row);write(logs/"before-reload.json",dumps(pred))
    write(logs/"trained.json",dumps(dict(contract=contract,pid=os.getpid(),updates=steps,unique_ids=len(set(plan)),samples_seen=len(plan),adapter_sha256=digest((adapter/"adapter_model.safetensors").read_bytes()),wall=time.monotonic()-t,peak_cuda=torch.cuda.max_memory_allocated(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("pool");p.add_argument("size",type=int);p.add_argument("mode",choices=["train","verify"]);a=p.parse_args();run(a.pool,a.size,a.mode)

