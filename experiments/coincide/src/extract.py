"""COINCIDE TinyLLaVA features; run one copy per assigned GPU."""
import argparse, concurrent.futures as cf, io, json, os, sys, time, types
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'upstream/COINCIDE_cluster'))
from tinyllava.model.language_model.llava_stablelm import TinyLlavaStablelmConfig,TinyLlavaStablelmForCausalLM
from tinyllava.model.language_model.stablelm.tokenization_arcade100k import Arcade100kTokenizer
from tinyllava.model.language_model.stablelm.modeling_stablelm_epoch import apply_rotary_pos_emb
from tinyllava.conversation import conv_templates
from tinyllava.mm_utils import tokenizer_image_token
LAYERS=(3,7,11,15,19)
def sdpa(self,hidden_states,attention_mask=None,position_ids=None,past_key_value=None,output_attentions=False,use_cache=False):
 assert not use_cache and past_key_value is None and not output_attentions
 b,n,_=hidden_states.shape
 def project(fn):return fn(hidden_states).reshape(b,n,self.num_heads,self.head_dim).transpose(1,2)
 q,k,v=map(project,(self.q_proj,self.k_proj,self.v_proj));d=self.rotary_ndims
 cos,sin=self.rotary_emb(v,seq_len=n)
 qr,kr=apply_rotary_pos_emb(q[...,:d],k[...,:d],cos,sin,position_ids)
 q=torch.cat([qr,q[...,d:]],-1);k=torch.cat([kr,k[...,d:]],-1)
 y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
 return self.o_proj(y.transpose(1,2).reshape(b,n,-1)),None,None
def native(raw):
 if 'messages' in raw:
  images=raw['images'];assert len(images)==1
  return raw['messages'],images[0]['bytes']
 return [{'role':'user','content':raw['user_content']},{'role':'assistant','content':raw['assistant_content']}],raw['image']
def prepare(row):
 messages,blob=native(row);conv=conv_templates['phi'].copy()
 for m in messages:
  if m['role']=='system':conv.system += ' '+m['content']
  else:conv.append_message({'user':'USER','assistant':'ASSISTANT'}[m['role']],m['content'])
 ids=tokenizer_image_token(conv.get_prompt(),token)
 assert ids.count(-200)==1
 pos=ids.index(-200);truncated=len(ids)+728>2048
 # Always retain the actual image. For a late image keep its preceding text suffix.
 if pos>=1319:
  ids=ids[:31]+ids[pos-(1318-31):];pos=ids.index(-200)
 ids=ids[:1320];assert -200 in ids
 with Image.open(io.BytesIO(blob)) as im:
  im=im.convert('RGB');side=max(im.size);pad=Image.new('RGB',(side,side),(127,127,127));pad.paste(im,((side-im.width)//2,(side-im.height)//2))
  px=processor.preprocess(pad,return_tensors='pt')['pixel_values'][0]
 return (ids,pos,px,truncated)
def encode(items,eager=False):
 imgs=torch.stack([x[2] for x in items]).to('cuda',dtype=torch.float16)
 vision=model.encode_images(imgs);assert vision.shape[1:]==(729,2048)
 L=max(len(x[0])+728 for x in items)
 inputs=vision.new_zeros(len(items),L,2048)
 vm=torch.zeros(len(items),L,dtype=torch.bool,device='cuda');lm=vm.clone()
 for i,(ids,pos,_,_) in enumerate(items):
  seq=torch.tensor(ids,device='cuda');txt=model.model.embed_tokens(seq.clamp_min(0))
  seq_len=len(ids)+728
  inputs[i,:seq_len]=torch.cat([txt[:pos],vision[i],txt[pos+1:]])
  vm[i,pos:pos+729]=True;lm[i,31:seq_len]=True;lm[i]&=~vm[i]
  if ids[-1]==token.pad_token_id:lm[i,seq_len-1]=False
 assert (vm.sum(1)==729).all() and (lm.sum(1)>0).all()
 outputs=[];hooks=[]
 def collect(module,args,out):
  def pool(mask):
   avg=(out.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
   return F.normalize(torch.tanh(avg.to(out.dtype)),dim=-1)
  outputs.append(torch.cat([pool(vm),pool(lm)],-1))
 for idx in LAYERS:hooks.append(model.model.layers[idx].self_attn.o_proj.register_forward_hook(collect))
 try:
  pos=torch.arange(L,device='cuda')[None]
  mask=None
  if eager:mask=torch.full((L,L),torch.finfo(inputs.dtype).min,dtype=inputs.dtype,device='cuda').triu(1).expand(len(items),1,L,L)
  for layer in model.model.layers[:20]:
   inputs=layer(inputs,position_ids=pos,attention_mask=mask,use_cache=False)[0]
 finally:
  for hook in hooks:hook.remove()
 out=torch.cat(outputs,-1)/np.sqrt(10.)
 assert out.shape==(len(items),20480) and torch.isfinite(out).all()
 return out.half().cpu().numpy()
def install_sdpa():
 for layer in model.model.layers[:20]:layer.self_attn.forward=types.MethodType(sdpa,layer.self_attn)
def block(prepared,pieces):
 global validated,micro,tuned

 if not validated:
  orig=encode(prepared[:1],True);install_sdpa();fast=encode(prepared[:1])
  sim=float(F.cosine_similarity(torch.from_numpy(orig).float(),torch.from_numpy(fast).float()).item());assert sim>.999,(sim,pieces[0][0][0])
  print('official o_proj against SDPA cosine',sim,flush=True);validated=True
 if not tuned and len(prepared)>=96:
  sample=prepared[:96];trials=[]
  for size in (16,32,48,96):
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
   try:
    for off in range(0,96,size):encode(sample[off:off+size])
    torch.cuda.synchronize();trials.append((time.monotonic()-t,size,torch.cuda.max_memory_allocated()//2**20))
   except torch.cuda.OutOfMemoryError:torch.cuda.empty_cache();break
  assert trials
  micro=min(trials)[1];tuned=True
  print('GPU microbatch timings (s,size,peak MiB)',trials,'selected',micro,flush=True)
 order=sorted(range(len(prepared)),key=lambda i:len(prepared[i][0]))
 result=np.empty((len(prepared),20480),dtype='float16');offset=0
 while offset<len(order):
  idx=order[offset:offset+micro]
  try:result[idx]=encode([prepared[i] for i in idx])
  except torch.cuda.OutOfMemoryError:
   if micro==1:raise
   micro=max(1,micro//2);torch.cuda.empty_cache();continue
  offset+=len(idx)
 offset=0
 for coords,f in pieces:
  stop=offset+len(coords);tmp=f.with_suffix('.part')
  with tmp.open('wb') as fd:np.savez(fd,features=result[offset:stop],rows=coords,truncated=[x[3] for x in prepared[offset:stop]])
  tmp.replace(f);print(f.name,len(coords),micro,torch.cuda.max_memory_allocated()//2**20,flush=True);offset=stop
 assert offset==len(prepared)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--rank',type=int,required=True);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
 torch.set_num_threads(1);torch.set_grad_enabled(False)
 base=ROOT/'models/reference';vision_path=ROOT/'models/SigLIP'
 cfg=TinyLlavaStablelmConfig.from_pretrained(base);cfg.mm_vision_tower=str(vision_path)
 model,report=TinyLlavaStablelmForCausalLM.from_pretrained(base,config=cfg,torch_dtype=torch.float16,output_loading_info=True)
 assert not report['missing_keys'] and not report['mismatched_keys'],report
 assert all(k.startswith('model.vision_tower.') for k in report['unexpected_keys']),report
 print('loaded pinned TinyLLaVA language and projector; separately loaded vision keys',len(report['unexpected_keys']),flush=True)
 tower=model.get_vision_tower();tower.load_model();model.eval().cuda().half()
 processor=tower.image_processor;token=Arcade100kTokenizer.from_pretrained(base)
 validated=False;tuned=os.getenv('COINCIDE_FIXED_BATCH') is not None;micro=int(os.getenv('COINCIDE_FIXED_BATCH',os.getenv('COINCIDE_BATCH','56')))
 world=int(os.getenv('COINCIDE_WORKERS','3'));assert world in (3,6) and 0<=args.rank<world
 directory=ROOT/('smoke_features' if args.smoke else 'features');directory.mkdir(exist_ok=True)
 shards=json.loads((ROOT/'manifests/shards.json').read_bytes());flags=dict(np.load(ROOT/'manifests/pool.npz'))
 pending={i for i in range(len(shards)) if (flags[str(i)]==1).any()}
 def blocks():
  while pending:
   progressed=False
   for i in sorted(pending.copy()):
    path=ROOT/'raw'/f'{i:02}.parquet'
    if not path.with_suffix('.parquet.verified').exists():continue
    pf=pq.ParquetFile(path);assert pf.metadata.num_rows==len(flags[str(i)])
    start=0
    for group in range(pf.num_row_groups):
     n=pf.metadata.row_group(group).num_rows
     lo=start;start+=n
     if (n<=2048 and (group+i)%world!=args.rank) or not (flags[str(i)][lo:start]==1).any():continue
     block_index=0
     for batch in pf.iter_batches(batch_size=128,row_groups=[group]):
      end=lo+len(batch);owner=(i+group+block_index)%world;block_index+=1
      if n>2048 and owner!=args.rank:
       lo=end;continue
      idx=np.nonzero(flags[str(i)][lo:end]==1)[0]
      f=directory/f'{i:02}-{lo:08}.npz'
      if len(idx) and not f.exists():
       raw=batch.to_pylist()
       if args.smoke:idx=idx[:3]
       yield [raw[k] for k in idx],lo+idx,f
       if args.smoke:return
      lo=end
    pending.remove(i);progressed=True
   if not progressed:time.sleep(4)

 def bundles(threads):
  groups=[];records=[]
  for rows,coords,f in blocks():
   groups.append((coords,f));records.extend(rows)
   if len(groups)>=bundle_size or args.smoke:
    yield list(threads.map(prepare,records)),groups
    groups=[];records=[]
  if groups:yield list(threads.map(prepare,records)),groups
 bundle_size=1 if args.smoke else int(os.getenv('COINCIDE_BUNDLE','4'))
 with cf.ThreadPoolExecutor(4 if world==6 else 8) as threads,cf.ThreadPoolExecutor(1) as reader:
  it=iter(bundles(threads));future=reader.submit(next,it,None)
  while True:
   item=future.result()
   if item is None:break
   future=reader.submit(next,it,None)
   block(*item);del item
