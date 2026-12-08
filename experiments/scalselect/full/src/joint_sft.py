from inputs import *
from transformers import Qwen3VLForConditionalGeneration,get_cosine_schedule_with_warmup,set_seed
from peft import LoraConfig,get_peft_model,PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
import sys,random,math,time
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from joint_data import JointRows
from prefetch import ordered_map, processor
from catalog import checksum
mode=sys.argv[1]
path=P('adapters/joint');path.mkdir(parents=True,exist_ok=True)
set_seed(42);started=time.monotonic()
rows=JointRows();chosen=rows.chosen;steps=math.ceil(len(chosen)/16)
dev=lines('configs/janus_visual_dev.jsonl')+lines('../manifests/vinci_dev.jsonl')
assert len(dev)==64 and {r['record_key'] for r in dev}.isdisjoint(chosen)
base=Qwen3VLForConditionalGeneration.from_pretrained('models',dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda'})
if mode=='reload':net=PeftModel.from_pretrained(base,path).eval()
else:
 targets=[k for k,m in base.named_modules() if '.language_model.layers.' in k and isinstance(m,torch.nn.Linear)]
 net=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,bias='none'))
 net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 params=[(k,p) for k,p in net.named_parameters() if p.requires_grad]
 assert params and all('.language_model.layers.' in k and 'lora_' in k for k,p in params)
 dump(path/'targets.json',{'modules':targets,'trainable_count':sum(p.numel() for _,p in params)})
offload_limit=int(os.environ.get('FULL_OFFLOAD_TOKENS','24576'))
oom_count=0
prior_log=P('logs/train.log')
if mode=='train' and prior_log.exists():
 with prior_log.open('rb') as f:
  f.seek(max(0,f.seek(0,2)-2**20))
  oom_count=f.read().count(b'CUDA out of memory')
 if oom_count:offload_limit=8192 if oom_count==1 else 1
print('activation_offload_from_tokens',offload_limit,flush=True)
def loss(r,train=False,prepared=None):
 x,q,v,a,b,_=prepare(r,True) if prepared is None else prepared
 x=x.to('cuda');a0,b0=r['target_span'];assert [a,b]==[a0,b0]
 # Only final assistant content tokens, causal shift; no template delimiters.
 offload=train and x.input_ids.size(1)>=offload_limit
 with torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext():
  z=base.model(**x,use_cache=False).last_hidden_state[0,a-1:b-1]
 y=x.input_ids[0,a:b]
 def ce(h,t):return torch.nn.functional.cross_entropy(base.lm_head(h).float(),t,reduction='sum')
 total=0
 for h,t in zip(z.split(256),y.split(256)):
  total+=checkpoint(ce,h,t,use_reentrant=False) if train else ce(h,t)
 return total,len(y)
@torch.inference_mode()
def evaluate(label):
 net.eval();out=[];cache=path/f'dev_{label}.jsonl'
 if cache.exists():out=lines(cache)
 done={v['key'] for v in out}
 for r in dev:
  k=r['record_key']
  if k not in done:
   l,c=loss(r);out.append(dict(key=k,nll=float(l),tokens=c));writelines(cache,out)
 val=sum(x['nll'] for x in out)/sum(x['tokens'] for x in out)
 by_pool={}
 for pool in ('janus','vinci'):
  frozen={d['record_key'] for d in lines('configs/janus_visual_dev.jsonl' if pool=='janus' else '../manifests/vinci_dev.jsonl')};items=[x for x in out if x['key'] in frozen]
  assert len(items)==len(frozen)==32
  by_pool[pool]=sum(x['nll'] for x in items)/sum(x['tokens'] for x in items)
 dump(path/f'dev_{label}_summary.json',{'joint':val,**by_pool})
 print('DEV',label,len(out),sum(x['tokens'] for x in out),val,by_pool,flush=True);return val
@torch.inference_mode()
def infer():
 net.eval();r=dev[0];x,*_=prepare(r,True);x=x.to('cuda');a,b=r['target_span']
 x['input_ids']=x.input_ids[:,:a];x['attention_mask']=x.attention_mask[:,:a]
 return net.generate(**x,max_new_tokens=8,do_sample=False,use_cache=True)[0,a:].tolist()
if mode=='reload':
 output=infer();original=json.loads((path/'probe.json').read_text());assert output==original['ids'],(output,original)
 dump(path/'reload.json',{'record_key':dev[0]['record_key'],'generated':tok.decode(output),'ids':output,'matches':True,'dev_nll':evaluate('adapter'),'peak_GiB':torch.cuda.max_memory_allocated()/2**30,'sec':time.monotonic()-started});sys.exit(0)
evaluate('base');net.train()
opt=torch.optim.AdamW([p for _,p in params],lr=1e-4,weight_decay=0.)
warm_steps=math.ceil(.03*steps)
def lr_factor(i):
 if i<warm_steps:return (i+1)/warm_steps
 return .5*(1+math.cos(math.pi*(i-warm_steps)/max(1,steps-warm_steps)))
sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_factor)
rng=random.Random(42);order=[]
while len(order)<steps*16:
 batch=chosen[:];rng.shuffle(batch);order.extend(batch)
order=order[:steps*16]
assert set(order)==set(chosen) and len(order)-len(chosen)<16
dump(path/'training_plan.json',{'steps':steps,'effective_batch':16,'seed':42,'id_hash':rows.signature,'unique':len(chosen),'slots':len(order),'extra':len(order)-len(chosen)})
state=path/'resume.pt';start=0
if state.exists():
 ck=torch.load(state,map_location='cpu',weights_only=False)
 assert ck['id_hash']==rows.signature and ck['steps']==steps;set_peft_model_state_dict(net,ck['lora']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
 torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda']);start=ck['step'];del ck
def prep_train(r):
 return r,prepare(r,True,processor=processor())
# Read SQLite on its owning thread and overlap future CPU preparation with backward.
torch.set_num_threads(1)
training_rows=(rows[k] for k in order[start*16:])
prefetched=ordered_map(prep_train,training_rows,workers=2)
# Keep extra decoder activations only in the length ranges measured on this GPU.
layers=list(base.model.language_model.layers)
assert all(layer.gradient_checkpointing for layer in layers)
retention_plan=json.loads(P('configs/activation_retention.json').read_text())
current_stride=0
for step in range(start,steps):
 opt.zero_grad(set_to_none=True);total=0;retained_counts=collections.Counter();batch=order[step*16:step*16+16]
 count=sum(rows.meta[k][1] for k in batch)
 for k in batch:
  r,prepared=next(prefetched);assert r['record_key']==k
  seq_len=prepared[0].input_ids.shape[1]
  stride=next((rule['stride'] for rule in retention_plan if seq_len<=rule['max_tokens']),0) if not oom_count else 0
  if stride!=current_stride:
   for index,layer in enumerate(layers):layer.gradient_checkpointing=(stride==0 or index%stride!=0)
   current_stride=stride
  retained_counts[stride]+=1
  l,c=loss(r,True,prepared);(l/count).backward();total+=l.detach().item()
 grad=torch.nn.utils.clip_grad_norm_([p for _,p in params],1.0)
 assert torch.isfinite(grad) and grad>0
 name,param=next((k,p) for k,p in params if 'lora_B' in k); before=param.detach().clone()
 lr=opt.param_groups[0]['lr'];opt.step();sched.step();delta=float((param.detach()-before).abs().max())
 audit=dict(retention_stride_counts=dict(retained_counts),total_steps=steps,step=step+1,loss=total/count,grad=float(grad),lr=lr,IDs=batch,tokens=count,delta_max=delta,param=name,peak_GiB=torch.cuda.max_memory_allocated()/2**30,sec=time.monotonic()-started)
 dump(path/f'step_{step+1}.json',audit);print(audit,flush=True)
 torch.save(dict(step=step+1,id_hash=rows.signature,steps=steps,lora=get_peft_model_state_dict(net),opt=opt.state_dict(),sched=sched.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),str(state)+'.tmp');os.replace(str(state)+'.tmp',state);dump('progress/training.json',audit)
history=[json.loads(f.read_text()) for f in path.glob('step_*.json')]
assert len(history)==steps and {s['step'] for s in history}==set(range(1,steps+1))
assert {k for s in history for k in s['IDs']}==set(chosen)
positive=sum(s['delta_max']>0 for s in history)
assert positive>0
dump(path/'coverage.json',{'optimizer_steps':steps,'steps_with_measured_delta':positive,'unique_selected_seen':len(chosen),'presentations':sum(len(s['IDs']) for s in history)})
net.save_pretrained(path);dump(path/'probe.json',{'record_key':dev[0]['record_key'],'ids':infer()})

