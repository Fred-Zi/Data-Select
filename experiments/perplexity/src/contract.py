from pathlib import Path
import re

from PIL import Image
from transformers import AutoProcessor

QWEN = "models/Qwen3-VL-8B-Instruct"
CLIP = "models/clip-vit-large-patch14"
LIMIT = 32768
SIZE = {"shortest_edge":65536,"longest_edge":1048576}


def processor():
    p=AutoProcessor.from_pretrained(QWEN,local_files_only=True,use_fast=True)
    p.image_processor.size=SIZE.copy()
    return p


def native(row):
    msgs=[]
    hashes=iter(row["image_sha256"])
    for m in row["messages"]:
        role=m["role"]
        if role not in ("user","assistant","system"):raise ValueError("unknown_role")
        parts=[]
        for piece in re.split(r"(<image>)",m["content"]):
            if piece=="<image>":
                if role!="user":raise ValueError("image_outside_user")
                if next(hashes,None) is None:raise ValueError("image_missing")
                parts.append({"type":"image"})
            elif piece:
                parts.append({"type":"text","text":piece})
        msgs.append({"role":role,"content":parts})
    if next(hashes,None) is not None:raise ValueError("unmapped_native_image")
    if not msgs or msgs[-1]["role"]!="assistant" or not row["messages"][-1]["content"].strip():
        raise ValueError("no_final_answer")
    return msgs


def image_path(h):
    return Path("data/images",h[:2],h)


def clip_text(row):
    return " ".join(("USER: " if m["role"]=="user" else "ASSISTANT: ") + 
                    (m["content"].replace("<image>","").strip() if "<image>" in m["content"] else m["content"])
                    for m in row["messages"] if m["role"] in ("user","assistant")).strip()


def templates(row,p):
    msgs=native(row)
    pre=p.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
    whole=p.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
    if not whole.startswith(pre) or whole[len(pre):] != row["messages"][-1]["content"]+"<|im_end|>\n":
        raise ValueError("template_boundary")
    return pre,whole


def eligibility(row,p):
    pre,whole=templates(row,p)
    dims=[]
    for h in row["image_sha256"]:
        with Image.open(image_path(h)) as im:
            dims.append((im.height,im.width))
    counts=p._get_num_multimodal_tokens(dims,size=SIZE).num_image_tokens if dims else []
    pre_ids,ids=p.tokenizer([pre,whole],add_special_tokens=False).input_ids
    if ids[:len(pre_ids)]!=pre_ids:raise ValueError("token_boundary")
    if ids[-2]!=p.tokenizer.convert_tokens_to_ids("<|im_end|>"):raise ValueError("end_boundary")
    if ids.count(p.image_token_id)!=len(counts):raise ValueError("unexpected_image_token")
    offset=sum(counts)-len(counts)
    n=len(ids)+offset
    if n>LIMIT:raise ValueError(f"overlength:{n}")
    return {"seq_len":n,"gt_tokens":len(ids)-1-len(pre_ids),"gt_start":len(pre_ids)+offset,
            "grid_token_counts":counts,"image_hw":dims}


def inputs(row,p,device, generation=False):
    import torch
    pre,full=templates(row,p)
    ims=[]
    for h in row["image_sha256"]:
        with Image.open(image_path(h)) as im:ims.append(im.convert("RGB"))
    out=p(text=pre if generation else full,images=ims or None,return_tensors="pt")
    ids=out.input_ids[0]
    expected_len=row["gt_start"] if generation else row["seq_len"]
    if len(ids)!=expected_len:raise ValueError(("length",len(ids),expected_len,row["record_key"]))
    grids=out.get("image_grid_thw")
    actual=(grids.prod(-1)//p.image_processor.merge_size**2).tolist() if grids is not None else []
    if actual!=row["grid_token_counts"] or (ids==p.image_token_id).sum().item()!=sum(actual):
        raise ValueError(("visual_grid",actual,row["grid_token_counts"]))
    return out.to(device)
