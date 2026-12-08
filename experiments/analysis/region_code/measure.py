import sys,os,json,hashlib,time
from pathlib import Path
D=Path(__file__).resolve().parent
import subprocess
def claim():
 gpu=os.environ['CUDA_VISIBLE_DEVICES']
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 if any(x.startswith(gpu+',') for x in apps.splitlines()):raise SystemExit(75)
import torch,numpy as np
claim()
_reservation=torch.empty(1,device='cuda:0')
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention
sys.path.insert(0,'/storage/zjs/code/selection_v2')
from focus import image_mapping,project_area
from analyze import token_bytes,token_roles
base='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
models={'pre':base,'post':'/storage/zjs/res/selection_v2/evaluation/legacy_holdout_20261106/models/vinci_random10_seed42_final'}
L=[17,18,19,20];arm=sys.argv[1]; normerr=.004
def atomic(p,b):
 t=p.with_suffix('.tmp');t.write_bytes(b);t.replace(p)
processor=AutoProcessor.from_pretrained(base,local_files_only=True)
tok=processor.tokenizer
model=Qwen3VLForConditionalGeneration.from_pretrained(models[arm],dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='eager',local_files_only=True).eval()
for c in json.loads((D/'cases.json').read_text()):
 d=D/c['id']; im=Image.open(d/'input.png').convert('RGB')
 msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=c['prompt'])])]
 text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
 inp=processor(text=[text],images=[im],return_tensors='pt').to('cuda:0')
 promptn=inp.input_ids.shape[1]
 ids0=inp.input_ids[0].tolist()
 g=image_mapping(ids0,inp.image_grid_thw.cpu().numpy(),model.config.image_token_id,processor.image_processor.merge_size)[0]
 vp=g['positions'];grid=g['grid']
 masks=np.stack([project_area(np.asarray(Image.open(d/(n+'.png')))/255.,grid).flatten() for n in c['labels']])
 for mode in ['matched','free']:
  dest=d/f'{arm}_{mode}.json'
  if dest.exists():continue
  gold=tok.encode(c['source'],add_special_tokens=False);buf={l:[] for l in L}
  def hook(mod,args,out):
   w=out[1][0]; assert w is not None
   q=w[:,promptn-1:promptn-1+len(gold)] if mode=='matched' else w[:,-1:]
   w=q.float().mean(0)
   img=w[:,vp.tolist()];history=w[:,promptn:].sum(-1,keepdim=True)
   buf[mod.layer_idx].append(torch.cat([img,history,w.sum(-1,keepdim=True)],1).detach().cpu().numpy())
  hooks=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,Qwen3VLTextAttention) and m.layer_idx in L];assert len(hooks)==4
  try:
   with torch.inference_mode():
    if mode=='free':
     ret=model.generate(**inp,max_new_tokens=640,do_sample=False,num_beams=1,use_cache=True)
     ids=ret[0,promptn:].tolist()
    else:
     ids=gold; extra=torch.tensor([gold],device=inp.input_ids.device);batch=dict(inp)
     for k in ('input_ids','attention_mask','mm_token_type_ids'):
      if k in batch:
       z=extra if k=='input_ids' else torch.ones_like(extra) if k=='attention_mask' else torch.zeros_like(extra)
       batch[k]=torch.cat([batch[k],z.to(batch[k].dtype)],1)
     model(**batch,use_cache=False,logits_to_keep=1)
  finally:
   for h in hooks:h.remove()
  layer=np.stack([np.concatenate(buf[l],0) for l in L]);assert layer.shape==(4,len(ids),len(vp)+2)
  assert np.max(np.abs(layer[:,:,-1]-1))<normerr and np.max(np.abs(layer[:,0,-2]))<1e-6
  # Eager returns bf16 weights. Normalize tiny rounding error for mass accounting.
  layer=layer/layer[:,:,-1:]; vis=layer[:,:,:-2]; mass=vis.sum(-1);hist=layer[:,:,-2];cond=vis/np.maximum(mass[:,:,None],1e-20)
  frac=cond@masks.T;area=masks.mean(1);lift=frac/area
  src,pieces=token_bytes(tok,ids);roles=token_roles(src,pieces,c);heat=cond.mean(0)
  rows=[]
  for j,(p,(n,r)) in enumerate(zip(pieces,roles)):
   vals=frac[:,j].mean(0);lifts=lift[:,j].mean(0)
   rows.append(dict(index=j,token_id=ids[j],piece=p.decode('utf8','replace'),region=n,role=r,image=float(mass[:,j].mean()),history=float(hist[:,j].mean()),other=float(1-mass[:,j].mean()-hist[:,j].mean()),fraction=vals.tolist(),lift=lifts.tolist(),layers_fraction=frac[:,j].tolist()))
  import base64
  # Keep absolute numerical probabilities; uint8 is for the per-token display only.
  peaks=heat.max(1,keepdims=True);preview=np.rint(255*np.sqrt(heat/np.maximum(peaks,1e-20))).astype('uint8')
  rec=dict(case=c['id'],arm=arm,mode=mode,model=models[arm],code=src,grid=grid,area=area.tolist(),rows=rows,labels=c['labels'],heat=base64.b64encode(preview.tobytes()).decode(),n=len(ids),truncated=mode=='free' and len(ids)==640 and ids[-1] not in tok.all_special_ids)
  atomic(dest,json.dumps(rec,ensure_ascii=False).encode());print(c['id'],arm,mode,len(ids),sum(r['region'] is not None for r in rows),flush=True)
