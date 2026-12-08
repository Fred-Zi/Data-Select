import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from public_data import atomic,jbytes,sha
from contract import CLIP,clip_text,image_path


def rows(pool,n):
    return [json.loads(line) for line in Path(f"manifests/{pool}/{n}.jsonl").open()]


def feature_path(r):
    # Include upstream CLIP weights, question/answer mapping and source media in the cache identity.
    digest=sha(jbytes(["clip-v1-32bd6428",r["record_key"],r["image_sha256"],clip_text(r)]))
    return Path("data/features",digest[:2],digest+".npz")


@torch.inference_mode()
def clip_stage(records):
    model=CLIPModel.from_pretrained(CLIP,local_files_only=True).to("cuda").eval()
    proc=CLIPProcessor.from_pretrained(CLIP,local_files_only=True,use_fast=False)
    todo=[r for r in records if not r["support_reason"] and not feature_path(r).exists()]
    for i in range(0,len(todo),8):
        batch=todo[i:i+8]
        texts=[clip_text(r) for r in batch]
        raw=proc.tokenizer(texts, truncation=False,verbose=False).input_ids
        tok=proc.tokenizer(texts,truncation=True,max_length=77,padding=True,return_tensors="pt").to("cuda")
        ims=[]
        for r in batch:
            with Image.open(image_path(r["image_sha256"][0])) as f:ims.append(f.convert("RGB"))
        pixels=proc.image_processor(ims,return_tensors="pt").to("cuda")
        txt=model.get_text_features(**tok); img=model.get_image_features(**pixels)
        feats=torch.cat([torch.nn.functional.normalize(img),torch.nn.functional.normalize(txt)],1)
        if feats.shape!=(len(batch),1536) or not torch.isfinite(feats).all():raise ValueError("bad CLIP projection")
        for r,v,ids in zip(batch,feats.cpu().numpy(),raw):
            dest=feature_path(r);dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(".tmp")
            with temp.open("wb") as f:np.savez(f,feature=v,untruncated_text_tokens=len(ids))
            temp.replace(dest)
        if i%400==0:print("clip",i+len(batch),len(todo),flush=True)


def exact_select(pool,n,stage1_n=None):
    rec=rows(pool,n); sorted_rec=sorted(rec,key=lambda r:r["record_key"])
    ok=[r for r in sorted_rec if not r["support_reason"]];fallback=[r for r in sorted_rec if r["support_reason"]]
    # Hamilton for scorable/unscorable branches, then deterministic ties.
    k=(len(rec)+5)//10
    sizes={"supported":len(ok),"unsupported":len(fallback)}
    quota={g:k*v//len(rec) for g,v in sizes.items()}
    for g in sorted(sizes,key=lambda g:(-(k*sizes[g]%len(rec)),g))[:k-sum(quota.values())]:quota[g]+=1
    train_path=Path(f"adapters/{pool}/{stage1_n or n}/joint/scorer.pt")
    w=torch.load(train_path,map_location="cpu",weights_only=True)["weight"].float()
    X=torch.from_numpy(np.stack([np.load(feature_path(r))["feature"] for r in ok]))
    difficulty=-(X@w.T).flatten()
    vec=torch.nn.functional.normalize(X,dim=1)
    current=difficulty.double().clone(); active=torch.ones(len(ok),dtype=torch.bool); chosen=[]; trace=[]
    # ok is pre-sorted by record_key so torch.argmax/stable sorting obeys ties.
    for step in range(quota["supported"]):
        idx=int(torch.argmax(current.masked_fill(~active,-torch.inf)))
        score=float(current[idx]); active[idx]=False;chosen.append(ok[idx]["record_key"])
        sim=vec@vec[idx]
        neighbors=torch.argsort(sim.masked_fill(~active,-torch.inf),descending=True,stable=True)[:min(int(active.sum()),10)].tolist()
        trace.append({"step":step+1,"id":chosen[-1],"current":score,"neighbors":[{"id":ok[j]["record_key"],"cos":float(sim[j]),"penalty":score*float(sim[j])**2} for j in neighbors]})
        if neighbors:current[neighbors]-=score*sim[neighbors].double().square()
    if int(n)==40:
        ref={i:float(v) for i,v in enumerate(difficulty)}
        ref_ids=[]
        for step in range(len(chosen)):
            idx=max(ref,key=ref.get);s=ref.pop(idx);ref_ids.append(ok[idx]["record_key"])
            # Independent scalar cosine computation, retaining only available neighbors.
            ns=sorted(ref,key=lambda j:(-float(torch.cosine_similarity(X[idx],X[j],dim=0)),j))[:10]
            for j in ns:ref[j]-=s*float(torch.cosine_similarity(X[idx],X[j],dim=0))**2
        if ref_ids!=chosen:raise ValueError(("reference selection mismatch",ref_ids,chosen))
    back=[r["record_key"] for r in sorted(fallback,key=lambda r:(sha(("42|fallback|"+r["record_key"]).encode()),r["record_key"]))[:quota["unsupported"]]]
    ordered=chosen+back
    if len(set(ordered))!=k:raise ValueError("budget")
    ix={r["record_key"]:i for i,r in enumerate(ok)};pos={v:i+1 for i,v in enumerate(ordered)}
    order=torch.argsort(difficulty,descending=True,stable=True).tolist()
    initial_ranks={ok[j]["record_key"]:rank for rank,j in enumerate(order,1)}
    scores=[]
    for r in sorted_rec:
        key=r["record_key"];i=ix.get(key)
        scores.append({"record_key":key,"pool":pool,"task":r["task"],"na":r["support_reason"],"initial_difficulty":None if i is None else float(difficulty[i]),
                       "initial_rank":initial_ranks.get(key),"selected_step":pos.get(key),"fallback":key in back,
                       "clip_text_tokens":None if i is None else int(np.load(feature_path(r))["untruncated_text_tokens"])})
    atomic(f"scores/{pool}_{n}.jsonl",b"".join(jbytes(s)+b"\n" for s in scores))
    atomic(f"selected_ids/{pool}_{n}.json",jbytes({"N":len(rec),"K":k,"quota":quota,"supported":len(ok),"selected":ordered,"fallback":back,"trace":trace,
          "ranker_pool_size":stage1_n or n,"scorer_sha256":sha(train_path.read_bytes()),"reference_checked":int(n)==40}))
    print("selection",pool,n,k,quota,flush=True)


if __name__=="__main__":
    import sys
    c,p,n=sys.argv[1:4]
    if c=="clip":clip_stage(rows(p,n));print("VRAM",torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())
    else:exact_select(p,n,sys.argv[4] if len(sys.argv)>4 else None)
