import os,sys,time,math
from common import *
import torch
from transformers import Qwen3VLForConditionalGeneration
from peft import LoraConfig,get_peft_model,PeftModel
method=sys.argv[1];warm=method=='warmup';torch.set_num_threads(8);torch.manual_seed(42);random.seed(42)
proc=processor();model=Qwen3VLForConditionalGeneration.from_pretrained(ROOT/'artifacts/Qwen',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
targets=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and 'language_model' in n and n.endswith(('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'))]
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,task_type='CAUSAL_LM'));model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads();model.config.use_cache=False
assert all('visual' not in n for n,p in model.named_parameters() if p.requires_grad)
params=[p for p in model.parameters() if p.requires_grad];first=next(p for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n);initial=first.detach().float().clone()
score=torch.nn.Linear(1536,1,bias=False).cuda();torch.nn.init.normal_(score.weight,std=.02)
if warm:
 rows=[]
 for source in ['JanusCode','VinciCoder']:
  rows.extend(r for r in json.loads((ROOT/'manifests'/f'{source}_train_40.json').read_text()) if r['encoding']['smoke4096'] and (ROOT/'artifacts/features'/f'{r["record_key"]}.clip.pt').exists())
 steps=3;params+=list(score.parameters())
else:
 rows=json.loads((ROOT/'selected_ids'/f'{method}.json').read_text())['records'];steps=1
assert rows
out=ROOT/'artifacts'/('self_filter_warmup' if warm else f'adapters/{method}');out.mkdir(parents=True,exist_ok=True)
if warm:dump(out/'score_init.json',{'weights':score.weight.detach().cpu().tolist()})
optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01);logs=[];started=time.time();torch.cuda.reset_peak_memory_stats()
def batch(r):
 b,meta=encode(proc,r,4096);return {k:v.cuda() for k,v in b.items()}
def evaluate():
 model.eval();res=[]
 for source in ['JanusCode','VinciCoder']:
  for r in json.loads((ROOT/'manifests'/f'{source}_dev_40.json').read_text()):
   if not r['encoding']['smoke4096']:continue
   b=batch(r)
   with torch.no_grad():loss=float(model(**b).loss)
   res.append({'record_key':r['record_key'],'source':source,'loss':loss,'supervised_tokens':int((b['labels'][:,1:]!=-100).sum())})
 model.train();return res
before=[] if warm else evaluate()
resume_path=out/'sample_checkpoint.pt'
resume=torch.load(resume_path,weights_only=False,map_location='cpu') if resume_path.exists() else None
if resume:
 model.load_state_dict(resume['adapter_state'],strict=False);optimizer.load_state_dict(resume['optimizer']);torch.set_rng_state(resume['rng']);torch.cuda.set_rng_state(resume['cuda_rng']);logs=resume['logs']
 if warm:score.load_state_dict(resume['score'])
for step in range(steps):
 if resume and step<resume['step']:continue
 model.train();optimizer.zero_grad();current=[rows[(step*16+i)%len(rows)] for i in range(16)];total_tokens=sum(r['encoding']['supervised_tokens'] for r in current);ce=[]
 if warm:features=torch.stack([torch.load(ROOT/'artifacts/features'/f'{r["record_key"]}.clip.pt',weights_only=True) for r in current]).cuda()
 for i,r in enumerate(current):
  if resume and step==resume['step'] and i<resume['micro']:
   if i==resume['micro']-1:
    for p,g in zip(params,resume['grads']):p.grad=g.cuda() if g is not None else None
   continue
  b=batch(r);loss=model(**b).loss
  factor=(b['labels'][:,1:]!=-100).sum()/total_tokens
  if warm:factor=factor*torch.softmax(score(features).flatten(),0)[i]*16
  (loss*factor).backward();entry={'step':step,'micro':i,'record_key':r['record_key'],'loss':float(loss.detach())};ce.append(entry);dump(out/f'progress/{step:03}_{i:02}.json',entry)
  import shutil
  assert shutil.disk_usage(ROOT).free>21*2**30,'disk reserve'
  checkpoint={'adapter_state':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'optimizer':optimizer.state_dict(),'step':step,'micro':i+1,'grads':[p.grad.detach().cpu() if p.grad is not None else None for p in params],'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'logs':logs,'score':score.state_dict() if warm else None}
  torch.save(checkpoint,out/'sample_checkpoint.tmp');(out/'sample_checkpoint.tmp').replace(out/'sample_checkpoint.pt')
 score_grad=float(score.weight.grad.norm()) if warm else None;grad=float(torch.nn.utils.clip_grad_norm_(params,1));lr=1e-4*.5*(1+math.cos(math.pi*step/steps))
 for g in optimizer.param_groups:g['lr']=lr
 optimizer.step();delta=float((first.detach().float()-initial).norm());entry={'step':step,'effective_batch':16,'microbatch':1,'accumulation':16,'lr':lr,'loss':sum(json.loads((out/f'progress/{step:03}_{i:02}.json').read_text())['loss'] for i in range(16))/16,'grad_norm':grad,'score_net_grad_norm':score_grad,'adapter_B_delta':delta,'ids':[r['record_key'] for r in current]};logs.append(entry);dump(out/'steps.json',logs);print(entry,flush=True)
 # Optimizer boundary checkpoint for restart, including RNG and exact sample schedule.
 torch.save({'optimizer':optimizer.state_dict(),'step':step+1,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},out/'optimizer.pt');model.save_pretrained(out)
 if warm:torch.save(score.state_dict(),out/'score_net.pt')
 checkpoint.update({'step':step+1,'micro':0,'grads':[],'adapter_state':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'optimizer':optimizer.state_dict(),'logs':logs,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()});torch.save(checkpoint,out/'sample_checkpoint.tmp');(out/'sample_checkpoint.tmp').replace(out/'sample_checkpoint.pt')
after=[] if warm else evaluate();dump(out/'metrics.json',{'method':method,'context':'smoke4096; 32K training NOT validated','warmup_steps':3 if warm else None,'steps':logs,'dev_before':before,'dev_after':after,'seconds':time.time()-started,'peak_allocated':torch.cuda.max_memory_allocated(),'trainable_parameters':sum(p.numel() for p in params),'warmup_fraction':.03,'warmup_steps_actual':int(.03*steps),'metric':'last-assistant teacher-forced token CE; local diagnostic, NOT official benchmark'})
if not warm:
 del optimizer,model;torch.cuda.empty_cache()
 base=Qwen3VLForConditionalGeneration.from_pretrained(ROOT/'artifacts/Qwen',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda();model=PeftModel.from_pretrained(base,out).eval();r=rows[0];msgs,images=native(r);text=proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True);b=proc(text=[text],images=images or None,return_tensors='pt');b={k:v.cuda() for k,v in b.items()}
 with torch.no_grad():gen=model.generate(**b,max_new_tokens=16,do_sample=False)
 dump(out/'reload_inference.json',{'record_key':r['record_key'],'new_tokens':gen[0,b['input_ids'].shape[1]:].tolist(),'text':proc.decode(gen[0,b['input_ids'].shape[1]:]),'adapter_reloaded':True})
