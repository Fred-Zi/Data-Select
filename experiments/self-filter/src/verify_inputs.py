import json
from pathlib import Path
import torch
from contract import inputs,processor
from train import initialize,loss_sum
from public_data import atomic,jbytes

torch.set_num_threads(2)
p=processor()
model,base=initialize()
model.eval()
checks=[]
found=set()
for f in sorted(Path("data/eligible").glob("*/*.jsonl")):
    if len(found)>=5:break
    with f.open() as stream:
        for line in stream:
            r=json.loads(line)
            k=(r["pool"],r["modality"],r["rounds"]>1)
            if k in found or r["seq_len"]>1800:continue
            x=inputs(r,p,"cuda"); labels=torch.full_like(x.input_ids,-100)
            a=r["gt_start"];n=r["gt_tokens"];labels[:,a:a+n]=x.input_ids[:,a:a+n]
            with torch.no_grad():
                custom=float(loss_sum(r,base,p)/n)
                original=float(base(**x,labels=labels,use_cache=False).loss)
            if abs(custom-original)>0.002:raise AssertionError((k,custom,original))
            found.add(k);checks.append({"record_key":r["record_key"],"role_sequence":r["roles"],"image_hashes":r["image_sha256"],
               "processor_grid":x["image_grid_thw"].tolist() if "image_grid_thw" in x else [],"image_tokens":r["grid_token_counts"],
               "seq_len":r["seq_len"],"gt_tokens":n,"first_label":int(labels[0,a]),"last_label":int(labels[0,a+n-1]),
               "first_gt_offset":a,"official_loss":original,"chunked_shifted_loss":custom})
            print(k,r["seq_len"],original,custom,flush=True)
            if len(found)>=5:break
atomic("logs/input_validation.json",jbytes(checks))
