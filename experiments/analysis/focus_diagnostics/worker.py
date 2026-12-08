import os,sys,json,time,math,shutil
from pathlib import Path
import numpy as np
import torch
from prepare import D,BASE,DB,h
sys.path.insert(0,'/storage/zjs/code/selection_v2')
from image_budget import configure_training_environment,configure,verify
configure_training_environment()
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from native_train_data import NativeRows,EncodedRows
from focus import image_mapping,layer_focus
from attention import QueryAttention
from adapter import canonical_prefill
from vinci_midfocus_20261113 import record
MODEL='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
from functools import lru_cache
@lru_cache(maxsize=4096)
def readmask(chunk,i):
 with np.load(BASE/'chunks'/(chunk+'.npz')) as z:return z[str(i)]
def mask(r):return readmask(r['chunk'],r['id'])
def ent(x):
 return -np.sum(x*np.log(np.maximum(x,1e-300)),axis=-1)/math.log(x.shape[-1])
def entropy(r,rows,mdl,proc,headcheck):
 raw,key,task=record(r['id']);conv,ims,_=canonical_prefill(raw,'vinci')
 inp=proc(text=[proc.apply_chat_template(conv,tokenize=False,add_generation_prompt=True)],images=ims,return_tensors='pt');verify(inp)
 ix=inp['input_ids'][0].numpy()
 mp=image_mapping(ix,inp['image_grid_thw'].numpy(),mdl.config.image_token_id,mdl.config.vision_config.spatial_merge_size)[0]
 assert list(mp['grid'])==r['grid'] and len(ix)-1==r['query']>max(mp['positions'])
 c=QueryAttention([r['query']],list(mp['positions']));c.attach(mdl,layers={17,18,19,20})
 # Capture the same selected query per head on a deterministic calibration subsample.
 c.reference=headcheck
 try:mdl(**inp.to('cuda'),use_cache=False,logits_to_keep=1)
 finally:c.close()
 a=np.stack([c.rows[i][0].numpy() for i in (17,18,19,20)]).astype('float64')
 mass=a.sum(1);assert min(mass)>0
 p=a/mass[:,None];hm=ent(p);t=mask(r);f=layer_focus(a,np.ones_like(t),t)
 assert abs(f.mean()-r['focus']) < max(.005,abs(r['focus'])*.01),(r['id'],f.mean(),r['focus'])
 head=None
 if headcheck:
  head=[]
  for l in (17,18,19,20):
   v=c._pending[l][0,:,0,:][:,mp['positions']].cpu().double().numpy()
   head.append(float(ent(v/v.sum(1)[:,None]).mean()))
 rng=np.random.default_rng(int(h('42:null:'+str(r['id']))[:16],16))
 att=p.mean(0).reshape(t.shape);y,x=np.where(t>0);H,W=t.shape
 shifts=[(i,j) for i in range(-int(y.min()),H-int(y.max())) for j in range(-int(x.min()),W-int(x.max())) if i or j]
 if len(shifts)>199:shifts=[shifts[j] for j in rng.choice(len(shifts),199,replace=False)]
 null=[float(np.sum(att*np.roll(t,(i,j),(0,1)))/t.mean()) for i,j in shifts]
 # Frozen calipers: same domain, split and exact grid; area within 10% relative,
 # centroid radius within .05 of normalised image size. Never match same group.
 matches=[s for s in rows if s['task']==r['task'] and s['split']==r['split'] and s['grid']==r['grid'] and s['group']!=r['group'] and abs(s['area']-r['area'])<=.1*r['area'] and abs(s['radius']-r['radius'])<=.05]
 matched=[]
 for j in rng.choice(len(matches),min(25,len(matches)),replace=False):
  tt=mask(matches[j]);matched.append(float((att*tt).sum()/tt.mean()))
 return dict(id=r['id'],H=hm.tolist(),M=mass.tolist(),F=f.tolist(),mean_head_H=head,null=null,position_null=matched)
def writer(path,row):
 with path.open('a') as fp:fp.write(json.dumps(row,allow_nan=False)+'\n')
def main():
 kind=sys.argv[1];idx=int(sys.argv[2]);n=int(sys.argv[3])
 path=D/f'{kind}-{idx}.jsonl'
 source=json.loads((D/('panel.json' if kind=='entropy' else 'ppl.json')).read_text())
 todo=source[idx::n];seen=set()
 if path.exists():
  with path.open('rb+') as fp:
   while True:
    pos=fp.tell();line=fp.readline()
    if not line:break
    if not line.endswith(b'\n'):fp.truncate(pos);break
    seen.add(json.loads(line)['id'])
 torch.set_num_threads(2)
 shared=os.environ.get('FOCUS_SHARED')=='1'
 if shared:
  free,total=torch.cuda.mem_get_info()
  if free<28*2**30:sys.exit(75)
  torch.cuda.set_per_process_memory_fraction((free-6*2**30)/total,0)
 mdl=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
 if kind=='ppl':
  from swift.model import get_model_processor
  from swift.template import get_template
  _,sp=get_model_processor(MODEL,model_type='qwen3_vl',load_model=False,download_model=False)
  tpl=get_template(sp,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise');tpl.set_mode('train')
  native=NativeRows(BASE/'pool.json');native.ids=np.array([i for i,b in todo]);enc=EncodedRows(native,tpl)
 else:proc=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
 with torch.inference_mode():
  for k,r in enumerate(todo):
   i=r[0] if kind=='ppl' else r['id']
   if i in seen:continue
   if shared and torch.cuda.mem_get_info()[0]<4*2**30:sys.exit(75)
   if shutil.disk_usage(D).free<21*2**30:sys.exit(75)
   if kind=='ppl':
    e=enc[k];lab=torch.as_tensor(e['labels'],device='cuda');active=torch.where(lab!=-100)[0];assert active.min()>0
    ins={'input_ids':torch.as_tensor(e['input_ids'],device='cuda').reshape(1,-1)}
    for name in ['pixel_values','image_grid_thw','mm_token_type_ids']:
     if name in e and e[name] is not None:
      val=torch.as_tensor(e[name],device='cuda');ins[name]=val.reshape(1,-1) if name=='mm_token_type_ids' else val
    if 'image_grid_thw' in ins:
     types=(ins['input_ids']==mdl.config.image_token_id).int()
     assert int(types.sum())==int(ins['image_grid_thw'].prod(dim=1).sum())//mdl.config.vision_config.spatial_merge_size**2
     if 'mm_token_type_ids' in ins:assert torch.equal(ins['mm_token_type_ids'].int(),types)
     else:ins['mm_token_type_ids']=types
    hidden=mdl.model(**ins,use_cache=False).last_hidden_state[0]
    loss=0.
    for z in active.split(64):
     logits=mdl.lm_head(hidden[z-1]).float()
     loss+=torch.nn.functional.cross_entropy(logits,lab[z],reduction='none').double().sum().item()
    ce=loss/len(active)
    if k==0:
     z=active[:min(8,len(active))]
     direct=mdl(**ins,logits_to_keep=z-1,use_cache=False).logits[0].float()
     assert torch.allclose(torch.nn.functional.cross_entropy(direct,lab[z]),torch.nn.functional.cross_entropy(mdl.lm_head(hidden[z-1]).float(),lab[z]),atol=.025)
    out=dict(id=i,arm=r[1],t=len(active),nll=loss,ppl=math.exp(ce))
   else:out=entropy(r,source,mdl,proc,k%100==0)
   writer(path,out)
   if idx==0 and k==2:(D/f'{kind}-0.pilot_ok').write_text(json.dumps(dict(samples=3,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,shared=shared)))
   if (k+1)%100==0:print(kind,idx,k+1,'/',len(todo),flush=True)
 (D/f'{kind}-{idx}.done').write_text(str(len(todo)))
if __name__=='__main__':
 try:main()
 except torch.cuda.OutOfMemoryError:
  if os.environ.get('FOCUS_SHARED')!='1':raise
  print('Shared GPU memory budget exhausted; preserving output and yielding',flush=True);sys.exit(75)
