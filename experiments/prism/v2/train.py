"""Full-context BF16 language LoRA, resumable at every accumulated sample."""
import os,sys,json,time,math,random,argparse,contextlib,shutil,hashlib,fcntl
import torch
from runtime import ROOT,CFG,records,processor,encode,native,lora_model,base_model,chunk_loss,dump
ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['warmup','sft','base-dev']);ap.add_argument('--source');ap.add_argument('--method');ap.add_argument('--stop-after-micro',type=int);args=ap.parse_args()
assert os.environ.get('CUDA_VISIBLE_DEVICES'),'explicit GPU required'
torch.set_num_threads(6);torch.manual_seed(42);random.seed(42);rr=records();proc=processor();FEATURE=ROOT/'artifacts/v2/features';MAN=ROOT/'manifests/public_seed42_v2';started=time.time()
if args.mode=='base-dev':out=ROOT/'artifacts/v2/base_dev'
elif args.mode=='warmup':out=ROOT/'artifacts/v2/self_filter_warmup100'
else:
 assert args.source and args.method
 out=ROOT/f'artifacts/v2/adapters/{args.source}/{args.method}'
out.mkdir(parents=True,exist_ok=True)
if (out/'complete.json').exists():print('ALREADY_COMPLETE',str(out));sys.exit(0)
def save(obj,path):
 size=sum(p.numel()*p.element_size() for p in obj.get('grads',[]) if p is not None) if isinstance(obj,dict) else 0
 with (ROOT/'artifacts/v2/checkpoint_write.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  assert shutil.disk_usage(ROOT).free>CFG['reserve_bytes']+max(size,600*1024**2),'persistent reserve guard'
  tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)
def batch(r):
 b,meta=encode(proc,r,32768);return {k:v.cuda() for k,v in b.items()},meta
def evaluate(model,tag,sources):
 model.eval();rows=[]
 for source in sources:
  keys=json.loads((MAN/f'{source}_dev.json').read_text())['ids']
  for k in keys:
   p=out/f'dev/{tag}/{k}.json'
   if p.exists():rows.append(json.loads(p.read_text()));continue
   t=time.time();b,m=batch(rr[k])
   with torch.inference_mode():loss=float(chunk_loss(model,b))
   result={'record_key':k,'source':source,'loss':loss,'supervised_tokens':m['supervised_tokens'],'tokens':m['tokens'],'seconds':time.time()-t};dump(p,result);rows.append(result)
   del b;torch.cuda.empty_cache()
 return {'samples':rows,'token_weighted_CE':sum(x['loss']*x['supervised_tokens'] for x in rows)/sum(x['supervised_tokens'] for x in rows),'macro_CE':sum(x['loss'] for x in rows)/len(rows),'metric':'local independent last-assistant teacher-forced CE; NOT an official benchmark'}
if args.mode=='base-dev':
 model=base_model().eval();metrics=evaluate(model,'base',['JanusCode','VinciCoder']);dump(out/'complete.json',metrics);print(json.dumps(metrics));sys.exit(0)
warm=args.mode=='warmup';steps=CFG['warmup_updates'] if warm else CFG['sft_updates'];model=lora_model();params=[p for p in model.parameters() if p.requires_grad];names=[n for n,p in model.named_parameters() if p.requires_grad];first=next(p for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n);assert float(first.norm())==0,'fresh base + zero LoRA B required'
score=torch.nn.Linear(1536,1,bias=False).cuda();torch.nn.init.normal_(score.weight,std=.02);score_init=score.weight.detach().cpu().clone()
if warm:params+=list(score.parameters())
optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
state_path=out/'state.pt';micro_path=out/'micro.pt';state=None;resume=None;logs=[];start_step=0
if warm:
 pools={s:[k for k in json.loads((MAN/f'{s}_train_10000.json').read_text())['ids'] if (FEATURE/f'{k}.clip.pt').exists()] for s in ['JanusCode','VinciCoder']}
 for keys in pools.values():random.Random(42).shuffle(keys)
 schedule=[]
 for step in range(steps):schedule.append([pools[s][(step*8+i)%len(pools[s])] for i in range(8) for s in ['JanusCode','VinciCoder']])
else:
 selected=json.loads((ROOT/f'selected_ids/v2/10000/{args.source}_{args.method}.json').read_text());keys=selected['selected_ids'];assert len(keys)==1000
 random.Random(42).shuffle(keys);schedule=[keys[i*16:(i+1)*16] for i in range(steps)]
 # Exercise the longest selected training record without changing the selected set or effective batch.
 longest=max(keys,key=lambda k:json.loads((FEATURE/f'{k}.json').read_text())['meta']['tokens']);flat=sum(schedule,[])
 if longest not in flat:schedule[0][0]=longest
 algorithm_keys=[k for k in keys if k not in set(selected['fallback_selected_ids'])];assert algorithm_keys,'No algorithm-supported selections to exercise'
 if not set(sum(schedule,[]))&set(algorithm_keys):schedule[0][1]=algorithm_keys[0]
dump(out/'schedule.json',{'ids':schedule,'steps':steps,'effective_batch':16,'microbatch':1,'accumulation':16,'selected_only':True,'max_length':32768,'base_reset':True,'seed':42,'source':args.source,'method':args.method,'score_initial_weights':score_init.tolist() if warm else None})
def state_dict(step):return {'step':step,'model':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'optimizer':optimizer.state_dict(),'score':score.state_dict() if warm else None,'logs':logs,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'elapsed_seconds':time.time()-started}
if state_path.exists():
 state=torch.load(state_path,map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=False);optimizer.load_state_dict(state['optimizer']);start_step=state['step'];logs=state['logs']
 if warm:score.load_state_dict(state['score'])
 if micro_path.exists():
  candidate=torch.load(micro_path,map_location='cpu',weights_only=False)
  if candidate['step']==start_step:resume=candidate
 torch.set_rng_state((resume or state)['cpu_rng']);torch.cuda.set_rng_state((resume or state)['cuda_rng'])
 if resume:
  prefix=schedule[start_step][:resume['micro']];dump(out/'resume_evidence.json',{'optimizer_boundary_step':start_step,'completed_prefix_ids':prefix,'resumed_micro':resume['micro'],'restored_gradient_tensors':sum(g is not None for g in resume['grads']),'gradient_L2':sum(float(g.float().square().sum()) for g in resume['grads'] if g is not None)**.5,'CPU_and_CUDA_RNG_restored':True,'state_and_micro_checkpoint_atomic':True})
 print('RESUMED',start_step,'micro',resume['micro'] if resume else 0,flush=True)
else:save(state_dict(0),state_path)
torch.cuda.reset_peak_memory_stats();model.train();micro_count=0
for step in range(start_step,steps):
 optimizer.zero_grad(set_to_none=True);keys=schedule[step];token_counts=[json.loads((FEATURE/f'{k}.json').read_text())['meta']['supervised_tokens'] for k in keys];den=sum(token_counts);begin=0
 if resume and resume['step']==step:
  begin=resume['micro']
  for p,g in zip(params,resume['grads']):p.grad=g.cuda() if g is not None else None
 if warm:features=torch.stack([torch.load(FEATURE/f'{k}.clip.pt',map_location='cpu',weights_only=True) for k in keys]).cuda()
 losses=[];maxlen=0;stepstart=time.time()
 for i,k in enumerate(keys):
  if i<begin:continue
  t=time.time();b,meta=batch(rr[k]);maxlen=max(maxlen,meta['tokens']);offload=meta['tokens']>8192
  with (torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else contextlib.nullcontext()):
   loss=chunk_loss(model,b);factor=token_counts[i]/den
   if warm:factor=factor*torch.softmax(score(features).flatten(),dim=0)[i]*16
   (loss*factor).backward()
  entry={'step':step,'micro':i,'record_key':k,'loss':float(loss.detach()),'supervised_tokens':token_counts[i],'tokens':meta['tokens'],'seconds':time.time()-t,'activation_cpu_offload':offload,'peak_allocated':torch.cuda.max_memory_allocated()};dump(out/f'progress/{step:03}_{i:02}.json',entry)
  save({'step':step,'micro':i+1,'grads':[p.grad.detach().cpu() if p.grad is not None else None for p in params],'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},micro_path)
  del b,loss;micro_count+=1
  if args.stop_after_micro and micro_count>=args.stop_after_micro:print('INTENTIONAL_SAMPLE_BOUNDARY_STOP',step,i+1,flush=True);sys.exit(75)
  torch.cuda.empty_cache()
 gn=float(torch.nn.utils.clip_grad_norm_(params,1.));sg=float(score.weight.grad.norm()) if warm else None;warmsteps=math.ceil(steps*.03);lr=1e-4*((step+1)/warmsteps if step<warmsteps else .5*(1+math.cos(math.pi*(step-warmsteps)/max(1,steps-warmsteps))))
 for group in optimizer.param_groups:group['lr']=lr
 optimizer.step();entries=[json.loads((out/f'progress/{step:03}_{i:02}.json').read_text()) for i in range(16)];log={'step':step+1,'loss':sum(x['loss']*x['supervised_tokens'] for x in entries)/sum(token_counts),'gradient_norm':gn,'score_gradient_norm':sg,'adapter_B_delta_from_base':float(first.detach().float().norm()),'lr':lr,'effective_batch':16,'microbatch':1,'accumulation':16,'max_tokens':max(x['tokens'] for x in entries),'seconds':time.time()-stepstart,'ids':keys};logs.append(log);dump(out/'steps.json',logs);save(state_dict(step+1),state_path);resume=None;print('OPTIMIZER',json.dumps(log),flush=True)
with (ROOT/'artifacts/v2/checkpoint_write.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert shutil.disk_usage(ROOT).free>CFG['reserve_bytes']+200*1024**2,'adapter save reserve guard'
 model.save_pretrained(out)
if warm:
 torch.save(score.state_dict(),out/'score_net.pt');torch.save({'optimizer':optimizer.state_dict()['state'][len(params)-1],'score_initial':score_init,'score_final':score.weight.detach().cpu(),'updates':steps},out/'score_learning_proof.pt');metrics={'updates':logs,'score_weight_L2_change':float((score.weight.detach().cpu()-score_init).norm()),'label':'100-update joint Qwen LoRA + 1536 CLIP score-net adaptation; limited-budget ranker, convergence not claimed'}
else:metrics=evaluate(model,'adapter',[args.source])
metrics.update(seconds_this_invocation=time.time()-started,peak_allocated=torch.cuda.max_memory_allocated(),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),trainable_names=names,contract={'dtype':'BF16 base, FP32 trainable LoRA','rank':16,'alpha':32,'dropout':.05,'language_all_linear':True,'vision_and_aligner_frozen':True,'max_length':32768,'GT_truncated':False,'image_pixels':[65536,1048576],'effective_batch':16,'updates':steps,'warmup_fraction':.03,'warmup_steps_actual':math.ceil(steps*.03),'optimizer':'AdamW','lr':1e-4,'seed':42,'scheduler':'cosine after warmup'},steps=logs)
if not warm:
 # Save, destroy the training model, then reload this adapter into a new base.
 del optimizer,model,params;torch.cuda.empty_cache()
 from peft import PeftModel
 model=PeftModel.from_pretrained(base_model(),out).eval();r=rr[schedule[0][0]];msgs,ims=native(r);text=proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True);b=proc(text=[text],images=ims or None,return_tensors='pt');b={k:v.cuda() for k,v in b.items()}
 with torch.inference_mode():z=model.generate(**b,max_new_tokens=32,do_sample=False,use_cache=True)
 dump(out/'reload_inference.json',{'record_key':r['record_key'],'adapter_reloaded':True,'new_tokens':z[0,b['input_ids'].shape[1]:].tolist(),'text':proc.decode(z[0,b['input_ids'].shape[1]:]),'generated_code_executed':False})
dump(out/'complete.json',metrics)
# Completed adapters retain their weights, steps and per-sample evidence; active resume files are task-owned redundant snapshots.
state_path.unlink(missing_ok=True);micro_path.unlink(missing_ok=True);print('COMPLETE',str(out),flush=True)
