import os,sys,time,copy,json,hashlib,resource,argparse,fcntl
import torch
from runtime import ROOT,CFG,records,processor,encode,dump,base_model,native
from attention import ChunkedAttention
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1);ap.add_argument('--scale',type=int,default=10000);ap.add_argument('--stage',choices=['qwen','clip'],default='qwen');ap.add_argument('--input-ids');args=ap.parse_args()
assert os.environ.get('CUDA_VISIBLE_DEVICES'),'explicit GPU assignment required'
torch.set_num_threads(6);torch.manual_seed(42);out=ROOT/'artifacts/v2/features';out.mkdir(parents=True,exist_ok=True);rr=records();keys=[]
fingerprint=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['v2/features.py','v2/attention.py','v2/runtime.py','scripts/common.py','configs/v2/run.json'])).hexdigest()
if args.input_ids:keys=json.loads((ROOT/args.input_ids).read_text())['ids']
else:
 for source in ['JanusCode','VinciCoder']:keys+=json.loads((ROOT/f'manifests/public_seed42_v2/{source}_train_{args.scale}.json').read_text())['ids']
keys=list(dict.fromkeys(keys));keys=[k for i,k in enumerate(keys) if i%args.workers==args.worker];start=time.time()
def atomic_save(obj,p):
 tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)
def claim(key):
 handle=(out/(key+'.claim')).open('a')
 try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);return handle
 except BlockingIOError:handle.close();return None
if args.stage=='clip':
 from transformers import CLIPModel,CLIPProcessor
 model=CLIPModel.from_pretrained(ROOT/'artifacts/CLIP',local_files_only=True).cuda().eval();proc=CLIPProcessor.from_pretrained(ROOT/'artifacts/CLIP',local_files_only=True)
 for j,k in enumerate(keys):
  r=rr[k];dest=out/f'{k}.clip.pt';status=out/f'{k}.clip.json'
  if r['image_count']!=1:continue
  if status.exists() and dest.exists():
   cached=json.loads(status.read_text())
   if cached.get('ok') and cached.get('text_format_version')==2 and cached.get('implementation_sha256')==fingerprint:continue
  lease=claim(k+'.clip')
  if lease is None:continue
  t=time.time();torch.cuda.reset_peak_memory_stats()
  try:
   msgs,images=native(r);text=' '.join(('USER: '+m['content'].replace('<image>','').strip()) if m['role']=='user' else ('ASSISTANT: '+m['content']) for m in r['messages'] if m['role'] in ['user','assistant']).strip()
   rawlen=len(proc.tokenizer(text,truncation=False)['input_ids']);b=proc(text=[text],images=images,return_tensors='pt',truncation=True,max_length=77);b={n:v.cuda() for n,v in b.items()}
   with torch.inference_mode():a=model.get_image_features(pixel_values=b['pixel_values']);z=model.get_text_features(input_ids=b['input_ids'],attention_mask=b['attention_mask']);f=torch.cat((a/a.norm(dim=-1,keepdim=True),z/z.norm(dim=-1,keepdim=True)),-1)[0].float().cpu()
   assert f.shape==(1536,);atomic_save(f,dest);dump(status,{'record_key':k,'ok':True,'implementation_sha256':fingerprint,'shape':[768,768],'text_format_version':2,'text_tokens_before_feature_truncation':rawlen,'feature_max_tokens':77,'target_answer_truncated':False,'seconds':time.time()-t,'peak_allocated':torch.cuda.max_memory_allocated()})
  except Exception as e:dump(status,{'record_key':k,'ok':False,'reason':repr(e),'seconds':time.time()-t})
  finally:lease.close()
  if j%100==0:print('CLIP',args.worker,j,len(keys),round(time.time()-start),flush=True)
else:
 proc=processor();model=base_model().eval();layers=model.model.language_model.layers;backend=ChunkedAttention(128);ALL_ATTENTION_FUNCTIONS.register('baseline_exact_chunked',backend);layers[0].self_attn.config=copy.deepcopy(layers[0].self_attn.config);layers[0].self_attn.config._attn_implementation='baseline_exact_chunked';saved={}
 def hook(name):
  def fn(module,inputs,outputs):saved[name]=(outputs[0] if isinstance(outputs,tuple) else outputs).detach().clone()
  return fn
 layers[0].register_forward_hook(hook('first'));layers[-1].register_forward_hook(hook('last'))
 for j,k in enumerate(keys):
  r=rr[k];status=out/f'{k}.json';dest=out/f'{k}.pt'
  if status.exists():
   cached=json.loads(status.read_text())
   if cached.get('ok') and cached.get('implementation_sha256')==fingerprint:continue
  lease=claim(k+'.qwen')
  if lease is None:continue
  t=time.time();torch.cuda.reset_peak_memory_stats();saved.clear()
  try:
   b,meta=encode(proc,r,32768);b.pop('labels');ids=b['input_ids'][0];vision=(ids==151655).nonzero().flatten().tolist();user=[];tid=proc.tokenizer;imstart=tid.convert_tokens_to_ids('<|im_start|>');imend=tid.convert_tokens_to_ids('<|im_end|>')
   for st in (ids==imstart).nonzero().flatten().tolist():
    end=next((i for i in range(st+1,len(ids)) if int(ids[i])==imend),len(ids))
    if tid.decode(ids[st+1:st+4]).startswith('user'):user.extend(i for i in range(st+3,end) if int(ids[i]) not in [151652,151653,151655])
   supported=bool(vision and user and min(user)>max(vision));backend.user=user if supported else [];backend.vision=vision if supported else [];backend.weights=None
   b={n:v.cuda() for n,v in b.items()}
   with torch.inference_mode():res=model.model(**b,use_cache=False)
   first=saved.pop('first')[0];last=saved.pop('last')[0];sv=torch.linalg.svdvals(last.float(),driver='gesvd');p=sv/sv.sum();f={'last':last[-1].float().cpu(),'info':float(-(p*p.clamp_min(1e-30).log()).sum()),'tau':float(p.max())}
   if vision:f['prism']=first[vision].float().mean(0).cpu()
   if supported:
    a=backend.weights;prob=a/a.sum();order=torch.argsort(prob,descending=True,stable=True);n=min(len(order),max(1,int((prob[order].cumsum(0)<=.9).sum())+1));chosen=[vision[i] for i in order[:n].tolist()];f['scal']=first[chosen].float().mean(0).cpu()
   atomic_save(f,dest);dump(status,{'record_key':k,'ok':True,'implementation_sha256':fingerprint,'support':{'PRISM':bool(vision),'ScalSelect':supported,'DataTailor':True,'Self-Filter':r['image_count']==1},'meta':meta,'seconds':time.time()-t,'peak_allocated':torch.cuda.max_memory_allocated(),'max_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'feature_position':'decoder0 output cloned before in-place DeepStack0; decoder35 output before final norm','scal_reason':None if supported else ('no_image' if not vision else 'native user text before final image or absent'),'attention_validation':backend.validation,'SVD':'exact cuSOLVER gesvd, no randomized approximation'})
   del first,last,res,b,sv,p,f
  except Exception as e:
   dump(status,{'record_key':k,'ok':False,'reason':repr(e),'seconds':time.time()-t});print('ERROR',k,repr(e),flush=True)
  finally:lease.close()
  saved.clear();torch.cuda.empty_cache()
  if j%20==0:print('QWEN',args.worker,j,len(keys),'seconds',round(time.time()-start),flush=True)
print('DONE',args.stage,args.worker,'seconds',round(time.time()-start),flush=True)
