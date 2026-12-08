import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3VLForConditionalGeneration, get_cosine_schedule_with_warmup

from contract import QWEN, inputs, processor
from hashlib import sha256
jbytes=lambda x:json.dumps(x,sort_keys=True,separators=(",",":")).encode()
sha=lambda b:sha256(b).hexdigest()



def initialize(adapter=None,base_only=False):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
    base=Qwen3VLForConditionalGeneration.from_pretrained(QWEN,dtype=torch.bfloat16,attn_implementation="sdpa",
              device_map={"":torch.cuda.current_device()},local_files_only=True)
    base.config.use_cache=False
    if base_only:
        return base,base
    if adapter:
        model=PeftModel.from_pretrained(base,adapter,is_trainable=False)
    else:
        matcher=r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=matcher,
                            bias="none",task_type="CAUSAL_LM"))
        names=[k for k,v in model.named_parameters() if v.requires_grad]
        if len(names)!=36*7*2 or any(".language_model.layers." not in k or "lora_" not in k for k in names):
            raise ValueError(("LoRA target check",len(names),names[:3]))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    return model,base


def tensor_digest(t):
    return sha(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def fingerprint(model):
    return sha(jbytes([(k,tensor_digest(v)) for k,v in get_peft_model_state_dict(model).items()]))


def loss_sum(row,base,p):
    sample=inputs(row,p,"cuda")
    hidden=base.model(**sample,use_cache=False,return_dict=True).last_hidden_state[0]
    start=row["gt_start"]; count=row["gt_tokens"]
    h=hidden[start-1:start-1+count]
    targets=sample.input_ids[0,start:start+count]
    if len(h)!=count or targets[-1].item()!=p.tokenizer.convert_tokens_to_ids("<|im_end|>"):raise ValueError("label boundary")
    def ce(hh,tt):
        return F.cross_entropy(base.lm_head(hh).float(),tt,reduction="sum")
    losses=[]
    for hh,tt in zip(h.split(128),targets.split(128)):
        losses.append(checkpoint(ce,hh,tt,use_reentrant=False) if torch.is_grad_enabled() else ce(hh,tt))
    return torch.stack(losses).sum()


@torch.no_grad()
def probe(row,base,p):
    sample=inputs(row,p,"cuda",generation=True)
    logits=base(**sample,logits_to_keep=1,use_cache=False).logits[0,-1].float()
    opt=base.generate(**sample,max_new_tokens=8,do_sample=False,use_cache=True)
    ids=opt[0,sample.input_ids.shape[1]:].tolist()
    return {"record_key":row["record_key"],"tokens":ids,"text":p.tokenizer.decode(ids),
            "last_logits_sample":logits[:32].tolist(),"logit_argmax":int(logits.argmax())}



def batch_loss_sum(rows,base,p):
    if len(rows)==1:
        return loss_sum(rows[0],base,p)
    from contract import templates,image_path
    from PIL import Image
    texts=[templates(r,p)[1] for r in rows]
    images=[]
    for r in rows:
        assert len(r['image_sha256'])==1
        with Image.open(image_path(r['image_sha256'][0])) as im:images.append(im.convert('RGB'))
    assert p.tokenizer.padding_side=='right'
    sample=p(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
    lengths=sample.attention_mask.sum(1).tolist()
    assert lengths==[r['seq_len'] for r in rows]
    grids=(sample.image_grid_thw.prod(-1)//p.image_processor.merge_size**2).tolist()
    assert grids==[r['grid_token_counts'][0] for r in rows]
    out=base.model(**sample,use_cache=False,return_dict=True).last_hidden_state
    hid=[];labels=[]
    for i,row in enumerate(rows):
        start=row['gt_start'];count=row['gt_tokens'];target=sample.input_ids[i,start:start+count]
        assert target[-1].item()==p.tokenizer.convert_tokens_to_ids('<|im_end|>')
        hid.append(out[i,start-1:start-1+count]);labels.append(target)
    def ce(h,t):return F.cross_entropy(base.lm_head(h).float(),t,reduction='sum')
    losses=[]
    for h,t in zip(torch.cat(hid).split(128),torch.cat(labels).split(128)):
        losses.append(checkpoint(ce,h,t,use_reentrant=False) if torch.is_grad_enabled() else ce(h,t))
    return torch.stack(losses).sum()
