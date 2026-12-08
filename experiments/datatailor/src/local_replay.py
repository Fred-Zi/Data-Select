"""Check SM89 outputs against committed A100 features for three frozen source coordinates."""
import hashlib,io,json,time
import numpy as np
import torch
from PIL import Image
from features import load_model
from records import load_proc,encode,write
from full_census import connect,raw_record
from full_io import PROD,catalog,NDATA
from full_paths import allocation
from local_index import ready,rows
from feature_concurrency import spectrum

def main():
    e=catalog()[26]
    while not ready(e):time.sleep(3)
    c=connect()
    mm=np.memmap(allocation("features-shard-26.bf16",0),dtype="<u2",mode="r").reshape(-1,NDATA)
    model=load_model();proc=load_proc();out=[];hook={}
    def capture(module,args):hook["pre"]=args[0]
    def last(module,args,x):hook["last"]=x
    lm=model.model.language_model
    hooks=[lm.norm.register_forward_pre_hook(capture),lm.layers[-1].register_forward_hook(last)]
    for slot in [0,50000,150000]:
        src,key,ans,img,ln,inf,tau=c.execute("select source_row,record_key,answer,imgs,length,info,tau from feats join records using(gid) where feats.sid=26 and slot=?",(slot,)).fetchone()
        _,r=next(rows(e,[src]));msgs,blobs=raw_record(e,r)
        assert hashlib.sha256(msgs[-1]["content"].encode()).digest()==ans
        assert b"".join(hashlib.sha256(b).digest() for b in blobs)==img
        pics=[]
        for b in blobs:
            with Image.open(io.BytesIO(b)) as im:pics.append(im.convert("RGB"))
        inp,_,audit=encode(proc,{"messages":msgs},images=pics)
        assert audit["length"]==ln
        with torch.inference_mode():
            model.model(**{k:v.to("cuda") for k,v in inp.items()},use_cache=False)
            assert hook["pre"].data_ptr()==hook["last"].data_ptr()
            v,i,t=spectrum(hook["pre"][0]);hook.clear()
        a=torch.from_numpy(mm[slot].copy()).view(torch.bfloat16).float();b=torch.from_numpy(v).view(torch.bfloat16).float()
        out.append(dict(record_key=key.hex(),slot=slot,source_row=src,length=ln,cosine=float(torch.cosine_similarity(a,b,dim=0)),old_info=inf,new_info=i,old_tau=tau,new_tau=t))
    for h in hooks:h.remove()
    ok=all(x["cosine"]>.995 and abs(x["old_info"]-x["new_info"])<.02 and abs(x["old_tau"]-x["new_tau"])<.005 for x in out)
    write(PROD/"logs/local-device-check.json",json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,rows=out,passed=ok),indent=2))
    if not ok:raise RuntimeError("A100 to 4090 overlap exceeds tolerance")
    write(PROD/"state/local-device-check.done","passed")
if __name__=="__main__":main()

