"""Produce resumable native-row blocks. Atlas of every declared public parquet shard."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import multiprocessing as mp
import os
import re
import time

from common import *
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

BLOCK=256
TOKEN=None
LAYOUT=None
CLIP_TOKEN=None

def worker_start():
    global TOKEN,LAYOUT,CLIP_TOKEN
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    from contract import processor,CLIP
    from transformers import AutoTokenizer
    LAYOUT=processor();TOKEN=LAYOUT.tokenizer
    CLIP_TOKEN=AutoTokenizer.from_pretrained(CLIP,local_files_only=True)


def prepare(e,first,raw_rows):
    from contract import templates,clip_text,SIZE
    prepared=[]
    for j,raw in enumerate(raw_rows):
        i=first+j
        row,blobs=simple_record(e,i,raw)
        meta={k:v for k,v in row.items() if k!="messages"}
        meta["source_uuid"]=raw.get("uuid")
        meta["roles"]=[m["role"] for m in row["messages"]]
        meta["answer_sha256"]=sha((row["messages"][-1]["content"] or "").encode()) if row["messages"] else None
        if not blobs or len(blobs)!=1 or not blobs[0]:
            meta["state"]="no_image" if not blobs else "invalid_or_unsupported_image_count"
            prepared.append((meta,None,None));continue
        try:
            pre,whole=templates(row,LAYOUT)
            with Image.open(io.BytesIO(blobs[0])) as im:
                h,w=im.height,im.width
                counts=LAYOUT._get_num_multimodal_tokens([(h,w)],size=SIZE).num_image_tokens
                prefix,ids=TOKEN([pre,whole],add_special_tokens=False,verbose=False).input_ids
                if ids[:len(prefix)]!=prefix or ids[-2]!=TOKEN.convert_tokens_to_ids("<|im_end|>") or ids.count(LAYOUT.image_token_id)!=1:
                    raise ValueError("token_boundary")
                length=len(ids)+counts[0]-1
                meta.update(seq_len=length,gt_tokens=len(ids)-1-len(prefix),gt_start=len(prefix)+counts[0]-1,
                            image_hw=[[h,w]],grid_token_counts=counts)
                if length>32768:raise ValueError("overlength")
                rgb=im.convert("RGB")
                nh,nw=(224,224*w//h) if h<=w else (224*h//w,224)
                rgb=rgb.resize((nw,nh),Image.Resampling.BICUBIC)
                dx=(nw-224)//2;dy=(nh-224)//2
                pixels=np.asarray(rgb.crop((dx,dy,dx+224,dy+224))).copy()
            text=clip_text(row)
            clip_ids=CLIP_TOKEN(text,verbose=False).input_ids
            meta["clip_text_tokens"]=len(clip_ids)
            if len(clip_ids)>77:clip_ids=clip_ids[:76]+[CLIP_TOKEN.eos_token_id]
            user=next(m["content"] for m in row["messages"] if m["role"]=="user")
            meta["query_before_image"]=any("<image>" in m["content"] and bool(m["content"].split("<image>")[0].strip()) for m in row["messages"] if m["role"]=="user")
            prefix_text=" ".join(re.findall(r"\w+|#",re.sub(r"\d+","#",user.lower().replace("<image>"," ")))[:8])
            meta["template_family"]=row["task"]+"|"+prefix_text
            meta["group_answer"]=sha(" ".join(row["messages"][-1]["content"].split()).encode())
            meta["state"]="visual_eligible"
        except (OSError,ValueError,IndexError,TypeError,Image.DecompressionBombError) as ex:
            meta["state"]=str(ex)[:160] or type(ex).__name__
            prepared.append((meta,None,None));continue
        if int(sha(("42|anchor|"+row["record_key"]).encode())[:8],16)%(128)==0:
            anchor=WORK/"anchors"/row["record_key"][:2]/row["record_key"]
            atomic(anchor.with_suffix(".image"),blobs[0])
            atomic(anchor.with_suffix(".json.gz"),gzip.compress(jbytes(dict(row,**{k:v for k,v in meta.items() if k not in row})),compresslevel=3,mtime=0))
            meta["anchor"]=True
        prepared.append((meta,pixels,clip_ids))
    return prepared


class Encoder:
    def __init__(self):
        import torch
        from contract import CLIP
        from transformers import CLIPModel,CLIPProcessor
        self.torch=torch
        self.model=CLIPModel.from_pretrained(CLIP,local_files_only=True).eval().to("cuda")
        self.proc=CLIPProcessor.from_pretrained(CLIP,local_files_only=True,use_fast=False)
        self.mean=torch.tensor(self.proc.image_processor.image_mean,device="cuda").view(1,3,1,1)
        self.std=torch.tensor(self.proc.image_processor.image_std,device="cuda").view(1,3,1,1)
        self.pad=self.proc.tokenizer.pad_token_id

    def encode(self,batch):
        torch=self.torch
        with torch.inference_mode():
            arr=np.stack([x[1] for x in batch])
            pixels=torch.from_numpy(arr).to("cuda").permute(0,3,1,2).float().div_(255).sub_(self.mean).div_(self.std)
            width=max(len(x[2]) for x in batch); tok=np.full((len(batch),width),self.pad,np.int64);mask=np.zeros_like(tok)
            for i,item in enumerate(batch):
                ids=item[2];tok[i,:len(ids)]=ids;mask[i,:len(ids)]=1
            img=self.model.get_image_features(pixel_values=pixels)
            txt=self.model.get_text_features(input_ids=torch.from_numpy(tok).to("cuda"),attention_mask=torch.from_numpy(mask).to("cuda"))
            feat=torch.cat((torch.nn.functional.normalize(img),torch.nn.functional.normalize(txt)),dim=1)
            if feat.shape!=(len(batch),1536) or not torch.isfinite(feat).all():raise ArithmeticError("nonfinite CLIP")
            return feat.cpu().numpy()


def block_path(e,i):
    return WORK/"features"/e["tag"]/f"{i:08}"


def commit(e,first,answer,encoder):
    prefix=block_path(e,first);prefix.parent.mkdir(exist_ok=True,parents=True)
    out=[x for sub in answer for x in sub]
    good=[x for x in out if x[1] is not None]
    feat=np.concatenate([encoder.encode(good[i:i+64]) for i in range(0,len(good),64)]) if good else np.empty((0,1536),np.float32)
    dst=prefix.with_suffix(".npy")
    with dst.with_suffix(".tmp").open("wb") as f:np.save(f,feat,allow_pickle=False)
    dst.with_suffix(".tmp").replace(dst)
    jf=prefix.with_suffix(".jsonl.gz")
    atomic(jf,gzip.compress(b"".join(jbytes(x[0])+b"\n" for x in out),compresslevel=1,mtime=0))
    atomic(prefix.with_suffix(".done"),jbytes({"first":first,"rows":len(out),"features":len(feat),
             "sha256_features":sha(dst.read_bytes()),"sha256_manifest":sha(jf.read_bytes())}))
    return len(out),len(feat)


def run(e,executor,encoder):
    done=WORK/"manifests"/(e["tag"]+".json")
    if done.exists():return
    audit=Path("logs/boundaries")/(Path(e["path"]).stem+".json")
    if e["pool"]=="janus":
        counts=json.loads(audit.read_bytes())
        if set(counts["image_count_assistant_turns"])=={"(0, 1)"}:
            atomic(done,jbytes({"tag":e["tag"],"rows":counts["total"],"eligible":0,"no_image":counts["total"],
                              "source":"public native role/image-path column audit","shard_lfs_sha256":e["lfs"]["oid"]}))
            print("skip-no-image",e["tag"],counts["total"],flush=True);return
    total=good=0
    pending=deque()
    def flush():
        nonlocal total,good
        start,jobs=pending.popleft()
        n,ng=commit(e,start,[j.result() for j in jobs],encoder)
        total+=n;good+=ng
        if (start//BLOCK)%32==0:print("row",e["tag"],start+n,good,flush=True)
    with shard(e) as local:
        reader=pq.ParquetFile(local,memory_map=True,pre_buffer=False)
        start=0
        for arr in reader.iter_batches(batch_size=BLOCK,use_threads=False):
            p=block_path(e,start).with_suffix(".done")
            if p.exists():
                state=json.loads(p.read_bytes())
                if state["rows"]!=arr.num_rows:raise ValueError("resume row range changed")
                total+=state["rows"];good+=state["features"]
            else:
                jobs=[]
                for i in range(0,arr.num_rows,16):
                    piece=arr.slice(i,min(16,arr.num_rows-i)).to_pylist()
                    jobs.append(executor.submit(prepare,e,start+i,piece))
                pending.append((start,jobs))
                if len(pending)>=3:flush()
            start+=arr.num_rows
        while pending:flush()
        if total!=reader.metadata.num_rows:raise ValueError("row census mismatch")
    atomic(done,jbytes({"tag":e["tag"],"rows":total,"eligible":good,"shard_lfs_sha256":e["lfs"]["oid"]}))
    print("finished",e["tag"],total,good,flush=True)


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    precision=json.loads((WORK/"configs/extract_precision.json").read_bytes())["chosen"]
    torch.set_float32_matmul_precision(precision)
    print("float32 matmul precision",precision,flush=True)
    enc=Encoder()
    with ProcessPoolExecutor(max_workers=int(os.getenv("SF_CPU_WORKERS","6")),mp_context=mp.get_context("spawn"),initializer=worker_start) as workers:
        for entry in listing():run(entry,workers,enc)
    atomic(WORK/"manifests/extracted.done",b"all 37 public shards accounted for\n")
