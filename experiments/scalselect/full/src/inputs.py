import json, re, hashlib, os, collections
from pathlib import Path
from PIL import Image
import io
import torch
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
P=Path
proc=AutoProcessor.from_pretrained('models',local_files_only=True,use_fast=True)
proc.image_processor.size={'shortest_edge':65536,'longest_edge':1048576}
tok=proc.tokenizer
SPECIAL=set(tok.all_special_ids)
def canonical(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def hashed(s):return hashlib.sha256(s.encode()).hexdigest()
def convert(r):
 out=[]; n=0
 for m in r['messages']:
  parts=[]
  for s in re.split('(<image>)',m['content']):
   if s=='<image>':parts.append({'type':'image'});n+=1
   elif s:parts.append({'type':'text','text':s})
  out.append(dict(role=m['role'],content=parts))
 if n!=len(r['images']):raise ValueError('placeholder_count')
 if out[-1]['role']!='assistant' or not r['messages'][-1]['content'].strip():raise ValueError('last_assistant')
 return out
def rendered(r):return proc.apply_chat_template(convert(r),tokenize=False,add_generation_prompt=False)
def prepare(r,pixels=False,processor=None):
 processor=proc if processor is None else processor
 tok=processor.tokenizer
 text=processor.apply_chat_template(convert(r),tokenize=False,add_generation_prompt=False); sizes=[]; imgs=[]
 for j,f in enumerate(r['images']):
  source=io.BytesIO(r['_image_bytes'][j]) if '_image_bytes' in r else P('cache/img')/f
  with Image.open(source) as im:
   w,h=im.size
   hh,ww=smart_resize(h,w,factor=32,min_pixels=65536,max_pixels=1048576)
   sizes.append(hh*ww//1024)
   if pixels:imgs.append(im.convert('RGB'))
 if pixels:
  x=processor(text=[text],images=imgs or None,return_tensors='pt')
  got=x.get('image_grid_thw',torch.empty((0,3))).prod(-1).div(4,rounding_mode='floor').tolist()
  assert got==sizes,(got,sizes)
 else:
  parts=text.split('<|image_pad|>')
  if len(parts)!=len(sizes)+1:raise ValueError('image rendering')
  expanded=parts[0]+''.join('<|image_pad|>'*n+s for n,s in zip(sizes,parts[1:]))
  x={'input_ids':torch.tensor([tok(expanded,add_special_tokens=False).input_ids])}
 v=x['input_ids'][0].tolist(); imid=tok.convert_tokens_to_ids('<|image_pad|>'); vis=[i for i,k in enumerate(v) if k==imid]
 if len(vis)!=sum(sizes):raise ValueError('visual_count')
 q=[]; ends=[]; start=tok.convert_tokens_to_ids('<|im_start|>');end=tok.convert_tokens_to_ids('<|im_end|>')
 # Match tokenized message headers and delimiters in exact message order.
 off=0
 for m in r['messages']:
  head=tok('<|im_start|>'+m['role']+'\n',add_special_tokens=False).input_ids
  while off<len(v) and v[off:off+len(head)]!=head:off+=1
  if off==len(v):raise ValueError('missing_role_header')
  a=off+len(head); b=v.index(end,a)
  if m['role']=='user':q.extend(i for i in range(a,b) if v[i] not in SPECIAL)
  ends.append((a,b));off=b+1
 a,b=ends[-1]; assert b>a and a>0
 return x,q,vis,a,b,sizes
def dump(path,x):path=P(path);t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False));os.replace(t,path)
def lines(path):return [json.loads(x) for x in P(path).open()]
def writelines(path,rows):p=P(path);t=p.with_suffix('.tmp');t.write_text(''.join(canonical(r)+'\n' for r in rows));os.replace(t,p)

