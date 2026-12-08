"""Frozen Qwen answer perplexity on the archived visual training population."""
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from contract import processor, templates, QWEN, LIMIT

root=Path(__file__).resolve().parents[1]
os.chdir(root)
def read(p):
    return json.loads(Path(p).read_bytes())
def sha_file(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    path=Path(p);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False));tmp.replace(path)
sources=read('manifests/sources.json')
shards=read('manifests/shards.json')
pool=np.load('manifests/pool.npz')
scratch=Path(os.getenv('PPL_SCRATCH','/dev/shm/ppl23702'))
scratch.mkdir(exist_ok=True,parents=True)
def get_shard(k,e):
    dest=scratch/(str(k)+'.parquet');part=dest.with_suffix('.part')
    if not dest.exists():
        if not part.exists() or part.stat().st_size!=e['size']:
            repo,rev=sources[e['pool']]
            url=f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{e['shard_path']}?download=true"
            subprocess.run(['curl','-fsSL','--connect-timeout','15','--retry','5','--retry-all-errors','--speed-limit','1024','--speed-time','90','-C','-','-o',str(part),url],check=True)
        if part.stat().st_size!=e['size'] or sha_file(part)!=e['sha256']:
            part.unlink(missing_ok=True);raise ValueError('incorrect parquet digest '+str(k))
        part.replace(dest)
    elif sha_file(dest)!=e['sha256']:
        raise ValueError('incorrect cached parquet '+str(k))
    return dest
def prepare(k,i,raw,processor_):
    e=shards[k]
    if e['pool']=='janus':
        blobs=[x['bytes'] for x in raw['images']];messages=raw['messages']
    else:
        blobs=[raw['image']];messages=[dict(role='user',content=raw['user_content']),dict(role='assistant',content=raw['assistant_content'])]
    assert len(blobs)==1 and blobs[0]
    key=hashlib.sha256(json.dumps([*sources[e['pool']],e['shard_path'],i],separators=(',',':')).encode()).hexdigest()
    imgsha=hashlib.sha256(blobs[0]).hexdigest()
    pres,whole=templates(dict(messages=messages,image_sha256=[imgsha]),processor_)
    tok=processor_.tokenizer([pres,whole],add_special_tokens=False,verbose=False).input_ids
    assert tok[1][:len(tok[0])]==tok[0] and tok[1][-2]==processor_.tokenizer.convert_tokens_to_ids('<|im_end|>')
    n=len(tok[1])-len(tok[0])-1
    with Image.open(io.BytesIO(blobs[0])) as im:
        im=im.convert('RGB')
    gridn=processor_._get_num_multimodal_tokens([(im.height,im.width)],size=processor_.image_processor.size).num_image_tokens[0]
    seq=len(tok[1])+gridn-1
    assert n>0 and seq<=LIMIT
    return (i,key,n,seq,whole,im,imgsha,hashlib.sha256(messages[-1]['content'].encode()).hexdigest(),gridn)

def jbytes(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def atomic(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
