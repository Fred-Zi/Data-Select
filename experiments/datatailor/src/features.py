import argparse,json, os, time, resource
from pathlib import Path
import numpy as np,torch
from transformers import Qwen3VLForConditionalGeneration
from records import encode,load_proc,lines,write,dumps,digest

def load_model():
    return Qwen3VLForConditionalGeneration.from_pretrained("downloads/model",dtype=torch.bfloat16,
        attn_implementation="sdpa",device_map={"":"cuda:0"},local_files_only=True).eval()
SIG="qwen3vl-0c351dd-final-prenorm-all-native-tokens-grid64-1024-v1"
def feature_path(pool,k):return Path("artifacts/features",SIG,pool,k+".npz")
def entropy(s):
    p=s/s.sum();valid=p>0
    return -(p[valid]*p[valid].log()).sum(),p.max()
def run(pool,size):
    rows=list(lines(f"manifests/{pool}/{size}.jsonl"))
    model=load_model();proc=load_proc();captured={}
    language=model.model.language_model
    def before(layer,args):captured["pre"]=args[0]
    def after(layer,args,out):captured["post"]=out
    h=language.norm.register_forward_pre_hook(before)
    h2=language.layers[-1].register_forward_hook(after)
    start=time.monotonic();done=0;refs=0;stats=[]
    Path("logs/feature-audit").mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            if not r["image_count"]:continue
            k=r["record_key"];fp=feature_path(pool,k);fp.parent.mkdir(parents=True,exist_ok=True)
            if fp.is_file() and (size!=40 or refs>=2):continue
            row_start=time.monotonic()
            inp,_,audit=encode(proc,r)
            assert audit["length"]==r["audit"]["length"]
            inp={k:v.to("cuda") for k,v in inp.items()}
            _=model.model(**inp,use_cache=False)
            assert captured["pre"].data_ptr()==captured["post"].data_ptr()
            x=captured["pre"][0].double()
            gram=x@x.T if x.shape[0]<=x.shape[1] else x.T@x
            eig=torch.linalg.eigvalsh(gram)
            s=eig.clamp_min(0).sqrt().flip([0])
            val,tau=entropy(s)
            if refs<2 and size==40:
                ref=torch.linalg.svdvals(x.float(),driver="gesvd")
                rv,rt=entropy(ref); err=abs(float(rv)-float(val)); terr=abs(float(rt)-float(tau))
                stats.append(dict(record_key=k,length=len(x),entropy_err=err,tau_err=terr));refs+=1
                assert err<1e-4 and terr<1e-5,(err,terr)
            vec=x[-1].float().cpu().numpy();score=float(val);t=float(tau)
            if not np.isfinite(score+t) or t<=0:raise ValueError(f"undefined spectrum {k}")
            with open(str(fp)+".tmp","wb") as f:np.savez(f,feature=vec,info=np.float32(score),tau=np.float32(t),length=len(x))
            os.replace(str(fp)+".tmp",fp)
            with open(f"logs/feature-audit/{pool}-{size}-samples.jsonl","a",buffering=1) as log:
                log.write(dumps(dict(record_key=k,tokens=len(x),seconds=time.monotonic()-row_start,peak_cuda=torch.cuda.max_memory_allocated()))+"\n")
            done+=1
            if done%25==0:print("features",pool,size,done,k,flush=True)
            del _,x,gram,eig,s,inp;captured.clear()
    h.remove();h2.remove()
    outcome=dict(n=len(rows),supported=sum(bool(r["image_count"]) for r in rows),new=done,seconds=time.monotonic()-start,peak_cuda=torch.cuda.max_memory_allocated(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,reference=stats)
    o=Path(f"logs/feature-audit/{pool}-{size}.json")
    if not o.exists() or done:write(o,dumps(outcome))
    with open(f"logs/feature-audit/{pool}-{size}-attempts.jsonl","a") as log:log.write(dumps(outcome)+"\n")
    print(outcome,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("pool");p.add_argument("size",type=int);a=p.parse_args();run(a.pool,a.size)

