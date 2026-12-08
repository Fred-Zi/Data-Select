import os,time,copy
from common import *
import torch
from transformers import Qwen3VLForConditionalGeneration,CLIPModel,CLIPProcessor
assert os.environ.get('CUDA_VISIBLE_DEVICES') not in [None,''],'explicit GPU required'
torch.set_num_threads(8);torch.manual_seed(42)
proc=processor();model=Qwen3VLForConditionalGeneration.from_pretrained(ROOT/'artifacts/Qwen',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();layers=model.model.language_model.layers
layers[0].self_attn.config=copy.deepcopy(layers[0].self_attn.config);layers[0].self_attn.config._attn_implementation='eager'
saved={}
def capture(name):
 def hook(m,inp,out):saved[name]=(out[0] if isinstance(out,tuple) else out).detach().clone()
 return hook
def attn(m,inp,out):saved['attn']=out[1].detach()
layers[0].register_forward_hook(capture('first'));layers[-1].register_forward_hook(capture('last'));layers[0].self_attn.register_forward_hook(attn)
def pre(m,args,kwargs):saved['second_input']=kwargs.get('hidden_states',args[0] if args else None).detach()
layers[1].register_forward_pre_hook(pre,with_kwargs=True)
for source in ['JanusCode','VinciCoder']:
 rows=json.loads((ROOT/'manifests'/f'{source}_train_40.json').read_text());out=ROOT/'artifacts/features';out.mkdir(exist_ok=True)
 for r in rows:
  dest=out/(r['record_key']+'.pt');status=out/(r['record_key']+'.json')
  if status.exists():continue
  t=time.time();saved.clear();torch.cuda.reset_peak_memory_stats()
  try:
   b,meta=encode(proc,r,4096);b.pop('labels');ids=b['input_ids'][0];vision=(ids==151655).nonzero().flatten();b={k:v.cuda() for k,v in b.items()}
   with torch.no_grad():res=model.model(**b,use_cache=False)
   # Layer output before DeepStack injection; next layer input after injection.
   first=saved['first'][0].float();last=saved['last'][0].float();sv=torch.linalg.svdvals(last);prob=sv/sv.sum();info=float(-(prob*prob.clamp_min(1e-30).log()).sum());feat={'last':last[-1].cpu(),'info':info,'tau':float(prob.max())}
   support={'PRISM':bool(len(vision)),'ScalSelect':False,'DataTailor':True,'Self-Filter':r['image_count']==1}
   if len(vision):feat['prism']=first[vision].mean(0).cpu()
   # User text tokens only, preserving native causal order. Exclude system and previous assistants.
   user=[];tid=proc.tokenizer;imstart=tid.convert_tokens_to_ids('<|im_start|>');imend=tid.convert_tokens_to_ids('<|im_end|>');starts=(ids==imstart).nonzero().flatten().tolist()
   for st in starts:
    end=next((i for i in range(st+1,len(ids)) if ids[i]==imend),len(ids));head=tid.decode(ids[st+1:st+4]);
    if head.startswith('user'):
     user.extend(i for i in range(st+3,end) if int(ids[i]) not in [151652,151653,151655])
   if len(vision) and user and min(user)>int(vision.max()):
    a=saved['attn'][0].float().mean(0)[user][:,vision].mean(0);p=a/a.sum();order=torch.argsort(p,descending=True,stable=True);n=min(len(order),max(1,int((p[order].cumsum(0)<=.9).sum())+1));chosen=vision[order[:n].cpu()];feat['scal']=first[chosen].mean(0).cpu();support['ScalSelect']=True
   deep=float((saved['second_input']-saved['first']).float().norm());torch.save(feat,dest)
   dump(status,{'record_key':r['record_key'],'ok':True,'support':support,'meta':meta,'seconds':time.time()-t,'peak_allocated':torch.cuda.max_memory_allocated(),'deepstack_delta_norm':deep,'feature_position':'decoder0 output before DeepStack0; decoder35 output before final norm','scal_query_rule':'all native user text after last image; otherwise NA'})
   print(source,r['record_key'],meta['tokens'],support,flush=True)
  except Exception as e:dump(status,{'record_key':r['record_key'],'ok':False,'reason':str(e),'seconds':time.time()-t});print('NA',r['record_key'],repr(e),flush=True)
  saved.clear();torch.cuda.empty_cache()
del model;torch.cuda.empty_cache()
clip=CLIPModel.from_pretrained(ROOT/'artifacts/CLIP',local_files_only=True).cuda().eval();cp=CLIPProcessor.from_pretrained(ROOT/'artifacts/CLIP',local_files_only=True)
for source in ['JanusCode','VinciCoder']:
 for r in json.loads((ROOT/'manifests'/f'{source}_train_40.json').read_text()):
  out=ROOT/'artifacts/features';dest=out/(r['record_key']+'.clip.pt')
  if dest.exists() or r['image_count']!=1:continue
  try:
   msgs,ims=native(r);text='\n'.join(m['content'] for m in r['messages'] if m['role'] in ['user','assistant']);x=cp(text=[text],images=ims,return_tensors='pt',truncation=True,max_length=77);x={k:v.cuda() for k,v in x.items()}
   with torch.no_grad():a=clip.get_image_features(pixel_values=x['pixel_values']);b=clip.get_text_features(input_ids=x['input_ids'],attention_mask=x['attention_mask']);f=torch.cat([a/a.norm(dim=-1,keepdim=True),b/b.norm(dim=-1,keepdim=True)],-1)
   assert f.shape==(1,1536);torch.save(f[0].cpu(),dest)
  except Exception as e:print('CLIP_ERROR',r['record_key'],repr(e),flush=True)
