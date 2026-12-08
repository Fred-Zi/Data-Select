import hashlib, json, os, tempfile
from pathlib import Path

def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data,str) else data).hexdigest()

def dumps(row):
    return json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)

def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,path)

def lines(path):
    with open(path) as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def as_jsonl(path,rows):
    write(path,"".join(dumps(row)+"\n" for row in rows))

def load_proc():
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained("downloads/model",local_files_only=True,use_fast=True)
    proc.image_processor.size={"shortest_edge":65536,"longest_edge":1048576}
    return proc

def pieces(row):
    out=[]
    for msg in row["messages"]:
        parts=[]
        for i,part in enumerate(msg["content"].split("<image>")):
            if i: parts.append({"type":"image"})
            if part: parts.append({"type":"text","text":part})
        out.append(dict(role=msg["role"],content=parts))
    return out

def encode(proc,row,images=None):
    from PIL import Image
    import torch
    parts=pieces(row)
    assert parts[-1]["role"]=="assistant"
    full=proc.apply_chat_template(parts,tokenize=False,add_generation_prompt=False)
    prefix=proc.apply_chat_template(parts[:-1],tokenize=False,add_generation_prompt=True)
    if not full.startswith(prefix) or full[len(prefix):]!=row["messages"][-1]["content"]+"<|im_end|>\n":
        raise ValueError("final assistant template boundary")
    imgs=[] if images is None else images
    if images is None:
        for h in row["image_sha256"]:
            with Image.open(Path("artifacts/images",h)) as im: imgs.append(im.convert("RGB"))
    inp=proc(text=[full],images=imgs or None,return_tensors="pt")
    ids=inp.input_ids[0]
    grid=inp.get("image_grid_thw",torch.empty((0,3),dtype=torch.long))
    nimg=proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    actual=ids.eq(nimg)
    counts=(grid.prod(dim=1)//(proc.image_processor.merge_size**2)).tolist()
    positions=torch.where(actual)[0].tolist()
    spans=[]
    for pos in positions:
        if spans and spans[-1][1]==pos: spans[-1][1]+=1
        else: spans.append([pos,pos+1])
    if len(grid)!=len(imgs) or [e-s for s,e in spans]!=counts: raise ValueError("image-grid/token mismatch")
    if any(not (64<=n<=1024) for n in counts): raise ValueError("image budget exceeded")
    prefix_ids=proc.tokenizer(prefix,add_special_tokens=False).input_ids
    expanded=[]
    i=0
    for tok in prefix_ids:
        if tok==nimg: expanded.extend([tok]*counts[i]);i+=1
        else: expanded.append(tok)
    lo=len(expanded); hi=len(ids)-1
    if ids[:lo].tolist()!=expanded or ids[hi-1].item()!=proc.tokenizer.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("token prefix/termination boundary")
    labels=torch.full_like(inp.input_ids,-100)
    labels[0,lo:hi]=ids[lo:hi]
    if hi-lo<2: raise ValueError("empty final answer")
    audit=dict(length=len(ids),supervised=hi-lo,first_label=lo,last_label=hi-1,grid=grid.tolist(),image_token_spans=spans,image_counts=counts,
               first_token=int(ids[lo]),last_token=int(ids[hi-1]),prediction_start=lo-1)
    return dict(inp),labels,audit

