"""Single mixed-source visual LoRA, with per-sample and optimizer recovery."""
import argparse,contextlib,gc,gzip,hashlib,io,json,math,os,random,sqlite3,time
from pathlib import Path
if "LOCAL_RANK" in os.environ:
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    os.environ["CUDA_VISIBLE_DEVICES"]=devices[int(os.environ["LOCAL_RANK"])]
import numpy as np,torch
import torch.distributed as dist
from datetime import timedelta
from PIL import Image
from peft import LoraConfig,PeftModel,get_peft_model
from full_census import connect
from full_io import PROD,catalog
from full_pack import read_row
from full_paths import allocation
from features import load_model
from records import encode,load_proc,digest,dumps,write
from sft import token_loss,core

def one(db,proc,gid):
    loc=db.execute("select a.pack,a.offset,a.nbytes,r.record_key,r.length,r.supervised,r.sid,r.nimg from assets a join records r using(gid) where gid=?",(int(gid),)).fetchone()
    payload,blobs=read_row(loc[:3]);assert payload["record_key"]==loc[3].hex() and len(blobs)==loc[7]>0
    imgs=[]
    for b,h in zip(blobs,payload["images"]):
        if hashlib.sha256(b).hexdigest()!=h:raise IOError("packed visual hash mismatch")
        with Image.open(io.BytesIO(b)) as im:imgs.append(im.convert("RGB"))
    inp,y,audit=encode(proc,{"messages":payload["messages"]},images=imgs)
    assert (audit["length"],audit["supervised"])==(loc[4],loc[5])
    return {k:v.to('cuda') for k,v in inp.items()},y.to('cuda'),audit,payload["record_key"]
@torch.inference_mode()
def evaluate(net,db,proc,label):
    net.eval();totals={};es=catalog();folder=PROD/"logs"/("dev-"+label);folder.mkdir(exist_ok=True,parents=True)
    for gid,sid in db.execute("select gid,sid from records where split='dev' order by gid"):
        src=es[sid]["pool"];f=folder/f"{gid}.json"
        if f.exists():r=json.loads(f.read_text())
        else:
            inp,y,a,k=one(db,proc,gid);v,n=token_loss(net,inp,y)
            r=dict(gid=gid,key=k,source=src,tokens=n,nll_sum=float(v),length=a["length"])
            write(f,dumps(r))
        g=totals.setdefault(src,[0,0,0.]);g[0]+=1;g[1]+=r["tokens"];g[2]+=r["nll_sum"]
    return {s:dict(samples=v[0],tokens=v[1],nll=v[2]/v[1]) for s,v in totals.items()}
@torch.inference_mode()
def probes(net,db,proc):
    net.eval();model=core(net);out={};es=catalog()
    for gid,sid in db.execute("select gid,sid from records where split='dev' order by length,gid"):
        p=es[sid]["pool"]
        if p in out:continue
        inp,y,a,k=one(db,proc,gid);cut=a['first_label']
        inp['input_ids']=inp['input_ids'][:,:cut];inp['attention_mask']=inp['attention_mask'][:,:cut]
        logits=model(**inp,logits_to_keep=1,use_cache=False).logits[0,-1].float().cpu()
        gen=model.generate(**inp,max_new_tokens=8,do_sample=False,use_cache=True)
        out[p]=dict(key=k,output_ids=gen[0,cut:].cpu().tolist(),top8=logits.topk(8).indices.tolist(),values=logits.topk(8).values.tolist())
        if len(out)==2:break
    assert len(out)==2;return out
def get_order(db,cfg):
    ids=np.fromiter((g for g, in db.execute("select gid from picked order by gid")),dtype=np.int64)
    rs=np.random.default_rng(cfg['seed']);arr=np.concatenate([rs.permutation(ids) for _ in range(cfg['epochs'])])
    if cfg.get("short_updates"):arr=arr[:cfg["short_updates"]*cfg["grad_accum"]]
    if not len(arr):raise ValueError("no eligible selected visual training examples")
    op=PROD/"training/mixed-order.npy"
    if op.exists():assert np.array_equal(np.load(op),arr)
    else:
        with op.with_suffix('.tmp').open('wb') as f:np.save(f,arr)
        os.replace(op.with_suffix('.tmp'),op)
    return arr
def rngpack():return torch.random.get_rng_state(),torch.cuda.get_rng_state(),random.getstate()
def restore(v):torch.random.set_rng_state(v[0]);torch.cuda.set_rng_state(v[1]);random.setstate(v[2])
def save_torch(path,data):
    tmp=Path(str(path)+'.partial')
    with tmp.open('wb') as f:torch.save(data,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def export_trace(db):
    for name,query in [
        ("optimizer","select report from sft_steps order by step"),
        ("samples","select pos,gid,key,tokens,loss,offload from sft_seen order by pos")
    ]:
        path=PROD/"training"/(name+".jsonl.gz")
        with gzip.open(str(path)+".tmp","wt") as f:
            for row in db.execute(query):
                value=row[0] if name=="optimizer" else dumps(dict(zip(("position","gid","record_key","supervised_tokens","loss","cpu_offload"),row)))
                f.write(value+"\n")
        os.replace(str(path)+".tmp",path)
def run(mode):
    if not (PROD/"state/assets.done").exists():raise RuntimeError("selected training assets incomplete")
    world=int(os.environ.get("WORLD_SIZE","1"));rank=int(os.environ.get("RANK","0"))
    if world>1:dist.init_process_group("nccl",timeout=timedelta(hours=8))
    def sync():
        if world>1:dist.barrier(device_ids=[0])
    db=connect();cfg=json.load(open(PROD/"configs/run.json"));seed=cfg["seed"]
    random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    proc=load_proc();base=load_model()
    if rank==0:get_order(db,cfg)
    sync()
    plan=get_order(db,cfg);bs=cfg["grad_accum"];steps=math.ceil(len(plan)/bs)
    selection=json.load(open(PROD/"state/selection.done"));contract=digest(dumps([selection['ordered_raw_id_sha256'],cfg,digest(plan.tobytes())]))
    adapter=PROD/"adapters/mixed-visual-final"
    if mode=="verify":
        tr=json.load(open(PROD/"state/trained.json"));assert tr["contract"]==contract
        with (adapter/"adapter_model.safetensors").open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==tr["sha256"]
        net=PeftModel.from_pretrained(base,str(adapter),is_trainable=False)
        p=probes(net,db,proc);assert p==json.load(open(PROD/"logs/before-reload.json"))
        scores=evaluate(net,db,proc,'reloaded-'+tr['sha256'][:16])
        write(PROD/"state/verified.json",dumps(dict(contract=contract,pid=os.getpid(),probes=p,dev=scores,peak_cuda=torch.cuda.max_memory_allocated())))
        return
    if rank==0:
        val=evaluate(base,db,proc,'base-'+contract[:16]);write(PROD/"logs/base-dev.json",dumps(val))
    sync()
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    mods=[n for n,m in base.named_modules() if isinstance(m,torch.nn.Linear) and n.startswith('model.language_model.layers.')]
    net=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=cfg['rank'],lora_alpha=cfg['alpha'],lora_dropout=cfg['dropout'],target_modules=mods,bias="none"))
    pars={n:v for n,v in net.named_parameters() if v.requires_grad}
    assert pars and all("lora_" in n and ".language_model.layers." in n for n in pars)
    if rank==0:write(PROD/"logs/trainable.json",dumps(dict(modules=mods,count=sum(v.numel() for v in pars.values()),trainable=list(pars))))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});net.config.use_cache=False
    short=db.execute("select gid from records where split='dev' order by length limit 1").fetchone()[0]
    net.eval()
    with torch.inference_mode():
        inp,y,a,k=one(db,proc,short);s,n=token_loss(net,inp,y);native=float(net(**inp,labels=y,use_cache=False).loss)
        err=abs(float(s)/n-native);assert err<0.015
        if rank==0:write(PROD/"logs/causal-reference.json",dumps(dict(key=k,native=native,chunked=float(s)/n,error=err,grid=a)))
    del inp,y,s;net.train()
    opt=torch.optim.AdamW(pars.values(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    warm=max(1,math.ceil(steps*cfg['warmup_ratio']))
    def factor(s):
        return (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    if rank==0:allocation("mixed-train-state.pt",2*sum(v.numel()*v.element_size()*3 for v in pars.values()))
    sync()
    state=allocation("mixed-train-state.pt",2*sum(v.numel()*v.element_size()*3 for v in pars.values()))
    volatile=Path(os.environ.get('DT_MICRO_STATE','/dev/shm'))/('dt-gradient-'+contract[:20]+f'-w{world}-r{rank}.pt')
    start=0
    db.executescript("""create table if not exists sft_seen(pos integer primary key,gid integer,key text,tokens integer,loss real,offload integer);
    create table if not exists sft_steps(step integer primary key,report text);""");db.commit()
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=False);assert ck['contract']==contract
        with torch.no_grad():
            for n,v in ck['model'].items():pars[n].copy_(v)
        opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);restore(ck['rng']);start=ck['step']
        with db:db.execute("insert or replace into sft_steps values(?,?)",(start,dumps(ck['report'])))
        del ck;print('resumed durable optimizer step',start,flush=True)
    for step in range(start,steps):
        ids=plan[step*bs:(step+1)*bs];opt.zero_grad(set_to_none=True);seen=0;losses=[];counts=[]
        if volatile.exists():
            m=torch.load(volatile,map_location='cpu',weights_only=False)
            assert m['contract']==contract
            if m['step']==step:
                for n,v in m['grads'].items():pars[n].grad=v.to(pars[n].device)
                restore(m['rng']);losses=m['losses'];counts=m['counts'];seen=len(losses)
            del m
        positions=list(range(rank,len(ids),world))
        for local_index in range(seen,len(positions)):
            j=positions[local_index]
            gid=int(ids[j]);pos=step*bs+j
            # Stable dropout on replay of at most one unfinished update after an instance restart.
            torch.manual_seed(seed+pos);torch.cuda.manual_seed_all(seed+pos)
            inputs,y,a,k=one(db,proc,gid);off=False
            try:
                loss,n=token_loss(net,inputs,y);(loss/(n*len(ids))).backward()
            except torch.OutOfMemoryError:
                off=True
            if off:
                if 'loss' in locals():del loss
                opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                if local_index:
                    m=torch.load(volatile,map_location='cpu',weights_only=False)
                    assert m['step']==step and len(m['losses'])==local_index
                    for name,v in m['grads'].items():pars[name].grad=v.to(pars[name].device)
                    del m
                torch.manual_seed(seed+pos);torch.cuda.manual_seed_all(seed+pos)
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    loss,n=token_loss(net,inputs,y);(loss/(n*len(ids))).backward()
            l=float(loss.detach())/n;del loss,inputs,y
            if not math.isfinite(l):raise ValueError(("nonfinite training loss",k))
            losses.append(l);counts.append(n)
            with db:db.execute("insert or replace into sft_seen values(?,?,?,?,?,?)",(pos,gid,k,n,l,int(off)))
            save_torch(volatile,dict(contract=contract,step=step,losses=losses,counts=counts,rng=rngpack(),grads={n:v.grad.detach().cpu() for n,v in pars.items() if v.grad is not None}))
        if world>1:
            # Each sample gradient was scaled by the global sample count, including the final partial batch.
            # Sum all participating gradients before clipping and applying the same AdamW update on each rank.
            for v in pars.values():
                if v.grad is None:v.grad=torch.zeros_like(v)
            grads=[v.grad for v in pars.values()]
            flat=torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            for g,f in zip(grads,torch._utils._unflatten_dense_tensors(flat,grads)):g.copy_(f)
            del flat
            aggregate=torch.tensor([sum(losses),sum(counts),len(losses)],device="cuda",dtype=torch.float64)
            dist.all_reduce(aggregate)
            total_loss,total_tokens,global_n=aggregate.tolist()
            assert int(global_n)==len(ids)
        else:total_loss,total_tokens=sum(losses),sum(counts)
        gnorm=float(torch.nn.utils.clip_grad_norm_(pars.values(),1.))
        if not math.isfinite(gnorm):raise ValueError("nonfinite grad norm")
        samplepar=next(v for name,v in pars.items() if 'lora_B' in name);pre=samplepar.detach().clone()
        lr=opt.param_groups[0]['lr'];opt.step();sched.step()
        delta=float((samplepar.detach()-pre).norm());del pre
        report=dict(step=step+1,total=steps,n=len(ids),positions=[step*bs,step*bs+len(ids)],world_size=world,rank_sample_counts=[len(range(r,len(ids),world)) for r in range(world)],loss=total_loss/len(ids),tokens=int(total_tokens),grad_norm=gnorm,lr=lr,lora_B_delta=delta,peak_cuda=torch.cuda.max_memory_allocated(),time=time.time())
        if rank==0:
            save_torch(state,dict(contract=contract,step=step+1,model={n:p.detach().cpu() for n,p in pars.items()},optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rngpack(),report=report))
            with db:db.execute("insert or replace into sft_steps values(?,?)",(step+1,dumps(report)))
            write(PROD/"state/train-progress.json",dumps(report))
            if step%20==0:print("mixed SFT",report,flush=True)
        sync();volatile.unlink(missing_ok=True)
    sync()
    if rank!=0:
        dist.destroy_process_group();return
    if world>1:dist.destroy_process_group()
    n,distinct=db.execute("select count(*),count(distinct gid) from sft_seen").fetchone()
    assert n==len(plan) and distinct==len(np.unique(plan))
    es=catalog();consumed={}
    for sid,count in db.execute("select sid,count(distinct gid) from sft_seen join records using(gid) group by sid"):
        src=es[sid]["pool"];consumed[src]=consumed.get(src,0)+count
    invalid=db.execute("select count(*) from sft_seen s left join picked p on s.gid=p.gid join records r on s.gid=r.gid where p.gid is null or r.nimg<1 or r.split!='train'").fetchone()[0]
    if invalid:raise ValueError("a training sample is outside the selected visual population")
    if not cfg.get("short_updates"):
        assert distinct==selection["K"] and consumed==selection["sources"]
    export_trace(db)
    net.save_pretrained(str(adapter));write(PROD/"logs/before-reload.json",dumps(probes(net,db,proc)))
    with (adapter/"adapter_model.safetensors").open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    write(PROD/"state/trained.json",dumps(dict(contract=contract,pid=os.getpid(),sha256=sha,optimizer_steps=steps,unique_ids=distinct,unique_by_source=consumed,invalid_training_rows=invalid,seen=n,epochs=cfg['epochs'],full_epoch=not cfg.get('short_updates'),peak_cuda=torch.cuda.max_memory_allocated())))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','verify']);run(p.parse_args().mode)

