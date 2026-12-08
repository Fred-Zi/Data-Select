"""One complete selected-data epoch. No record substitution, no GT truncation."""
import contextlib
import json
import math
import sqlite3
import time
import zlib

from ppl_data import root as WORK, read, atomic, jbytes, sha
from pathlib import Path
import os,hashlib
import torch
from transformers import get_cosine_schedule_with_warmup
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from sft_utils import initialize,fingerprint,loss_sum,probe,save_torch
from contract import processor,inputs
from concurrent.futures import ThreadPoolExecutor


def main():
    ready=json.loads((WORK/"manifests/train_ready.json").read_bytes())
    sel=json.loads((WORK/"selected_ids/done.json").read_bytes());n=sel["K"]
    if ready["mode"]!="one_epoch" or ready["distinct_sft_ids"]!=n:raise ValueError("full-epoch contract mismatch")
    order=json.loads((WORK/"manifests/train_order.json").read_bytes())
    if len(order)!=n or set(order)!=set(range(1,n+1)):raise ValueError("invalid mixed order")
    os.chdir(WORK)
    d=Path("adapters/mixed")/str(n)/"sft";d.mkdir(parents=True,exist_ok=True)
    if (d/"done.json").exists():return
    identity=sha(jbytes([sel["identity"],ready["ordered_id_sha256"],"qwen-bf16-lora16-final-epoch-v1",
                        sha((WORK/"configs/final_budget.json").read_bytes()),sha((WORK/"configs/full.json").read_bytes())]))
    p=processor()
    model,base=initialize()
    initial=fingerprint(model);model.train()
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    steps=ready["updates"]
    sched=get_cosine_schedule_with_warmup(opt,math.ceil(steps*.03),steps)
    state=d/"resume.pt";events=d/"steps.jsonl"; start=0;last_offset=0
    if state.is_file():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        if ck["identity"]!=identity:raise ValueError("checkpoint input mismatch")
        set_peft_model_state_dict(model,ck["adapter"])
        opt.load_state_dict(ck["opt"]);sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["gpu_rng"])
        start=ck["step"];last_offset=ck["event_byte_offset"];del ck
    events.touch()
    with events.open("rb+") as f:
        if f.seek(0,2)<last_offset:raise IOError("truncated committed event log")
        f.truncate(last_offset)
    db=sqlite3.connect(f"file:{WORK/'manifests/selected_native.sqlite'}?mode=ro",uri=True)
    frozen_ptrs={v.untyped_storage().data_ptr() for v in model.parameters()}
    def pack(v):
        if v.is_cuda and v.numel()*v.element_size()>=1024**2 and v.untyped_storage().data_ptr() not in frozen_ptrs:
            return (v.device,v.detach().to("cpu"))
        return v
    def unpack(v):
        if isinstance(v,tuple):return v[1].to(v[0])
        return v
    atomic(d/"config.json",jbytes({"identity":identity,"lr":1e-4,"seed":42,"logical_batch":16,"updates":steps,"last_batch":ready["last_batch"],
          "base_init":initial,"score_net_checkpoint_loaded":False,"context":32768,"language_lora_numel":sum(v.numel() for v in params),
          "offload":"saved non-parameter activations for native sequences >=18,000 tokens","checkpoint_interval":8}))
    print("epoch started at committed step",start,"of",steps,flush=True)
    with events.open("ab",buffering=0) as event, ThreadPoolExecutor(1) as loading:
        for step in range(start,steps):
            nums=order[step*16:(step+1)*16]
            batch=[json.loads(zlib.decompress(db.execute("select raw_zlib from samples where sel=?",(i,)).fetchone()[0])) for i in nums]
            total=sum(r["gt_tokens"] for r in batch); losses=[]; tic=time.monotonic()
            prepared=loading.submit(inputs,batch[0],p,"cpu")
            for index,r in enumerate(batch):
                sample=prepared.result()
                if index+1<len(batch):prepared=loading.submit(inputs,batch[index+1],p,"cpu")
                c=torch.autograd.graph.saved_tensors_hooks(pack,unpack) if r["seq_len"]>=18000 else contextlib.nullcontext()
                with c:
                    mass=loss_sum(r,base,p,sample)
                    (mass/total).backward()
                losses.append(float(mass.detach()));del mass,sample
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            lr=opt.param_groups[0]["lr"];opt.step();sched.step();opt.zero_grad(set_to_none=True)
            data={"step":step+1,"effective_batch":len(batch),"loss":sum(losses)/total,"gt_tokens":total,"sample_loss_sums":losses,
                  "record_keys":[r["record_key"] for r in batch],"selected_positions":nums,"sources":[r["pool"] for r in batch],
                  "seq_len":[r["seq_len"] for r in batch],"grad_norm":grad,"lr":lr,"wall_s":time.monotonic()-tic}
            event.write(jbytes(data)+b"\n")
            if (step+1)%8==0 or step+1==steps or step==0:
                os.fsync(event.fileno())
                save_torch(state,{"identity":identity,"step":step+1,"event_byte_offset":event.tell(),
                  "adapter":get_peft_model_state_dict(model),"opt":opt.state_dict(),"sched":sched.state_dict(),
                  "cpu_rng":torch.get_rng_state(),"gpu_rng":torch.cuda.get_rng_state()})
                atomic(d/"progress.json",jbytes({"committed_steps":step+1,"total_steps":steps,
                    "committed_samples":min((step+1)*16,n),"target_samples":n,"identity":identity}))
                print("committed step",step+1,steps,"loss",data["loss"],"max_len",max(data["seq_len"]),flush=True)
    model.eval()
    model.save_pretrained(d/"adapter",safe_serialization=True)
    final=fingerprint(model)
    if initial==final:raise ValueError("unchanged final adapter")
    dev=json.loads(Path("manifests/mixed/dev.jsonl").open().readline())
    atomic(d/"pre_reload_probe.json",jbytes(probe(dev,base,p)))
    expected=sqlite3.connect(f"file:{WORK/'selected_ids/coordinates.sqlite'}?mode=ro",uri=True)
    expected_keys=dict(expected.execute("select sel,key from selected"))
    expected.close()
    coverage=set();peak=0; sources={}
    for line in events.open():
        ev=json.loads(line)
        for v,key in zip(ev["selected_positions"],ev["record_keys"],strict=True):
            if v in coverage:raise ValueError("repeated sample within epoch")
            if expected_keys[v]!=key:raise ValueError(("trained ID differs from globally selected ID",v))
            coverage.add(v)
        peak=max(peak,max(ev["seq_len"]))
        for s in ev["sources"]:sources[s]=sources.get(s,0)+1
    if coverage!=set(order) or sources!=sel["selected_by_source"]:raise ValueError(("epoch coverage",sources))
    with (d/"adapter/adapter_model.safetensors").open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    atomic(d/"done.json",jbytes({"identity":identity,"N":sel["N"],"K":n,"unique_seen":len(coverage),"seen_by_source":sources,
         "steps":steps,"last_batch":ready["last_batch"],"base_init":initial,"final_params":final,"adapter_sha256":digest,
         "max_seq_len":peak,"peak_cuda_allocated":torch.cuda.max_memory_allocated(),"peak_cuda_reserved":torch.cuda.max_memory_reserved()}))
    db.close()


if __name__=="__main__":main()
