import argparse,contextlib,gzip,hashlib,json,math,os,random,sqlite3,time,zlib
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
from transformers import get_cosine_schedule_with_warmup
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from layout import R,K
from model import initialize,processor,loss_sum,probe,fingerprint,batch_loss_sum
os.chdir(R)
target_lock=json.loads((R/'source_lock.json').read_bytes())['models']['target']
weights={k:v for k,v in target_lock['files'].items() if k.endswith('.safetensors')}
assert len(weights)==4
while not all((R/'models/target'/(k+'.verified')).is_file() for k in weights):time.sleep(15)
assert all((R/'models/target'/(k+'.verified')).read_text()==v for k,v in weights.items())
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',timeout=timedelta(hours=2))
def sync_sum(t):dist.all_reduce(t,op=dist.ReduceOp.SUM);return t
def save(obj,path):
 tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)
def atomic_json(data,path):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(path)
def get(db,pos):
 return json.loads(zlib.decompress(db.execute('select raw from samples where pos=?',(int(pos),)).fetchone()[0]))
def main(run_pilot=None):
 parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
 if run_pilot is not None:args.smoke=run_pilot
 d=R/('pilot_sft' if args.smoke else 'sft');d.mkdir(exist_ok=True)
 dbs={int(f.stem):sqlite3.connect(f'file:{f}?mode=ro',uri=True) for f in sorted((R/'data').glob('*.sqlite'))}
 index={};dev=[]
 for i,db in dbs.items():
  for pos,length,gt,k in db.execute('select pos,length,gt,key from samples'):
   if pos>=0:index[pos]=(i,length,gt,k)
   else:dev.append((i,pos))
 n=len(index)
 if not args.smoke:
  assert n==K and len(dev)==64 and sorted(index)==list(range(K))
  with gzip.open(R/'selected_ids/ids.jsonl.gz','rt') as f:
   for pos,row in enumerate(f):assert index[pos][3]==json.loads(row)['record_key']
   assert pos+1==K
 order=list(index);order.sort();random.Random(42).shuffle(order)
 if args.smoke:order=order[:32]
 steps=math.ceil(len(order)/16)
 model,base=initialize();p=processor();p.tokenizer.padding_side='right'
 if args.smoke:
  small=sorted(order,key=lambda j:index[j][1])[:2];examples=[get(dbs[index[j][0]],j) for j in small];model.eval()
  with torch.no_grad():
   separate=sum(float(loss_sum(row,base,p)) for row in examples);joint=float(batch_loss_sum(examples,base,p))
  assert abs(joint-separate)<=.012*max(1.,separate),(joint,separate)
  if rank==0:atomic_json(dict(single_sum=separate,batched_sum=joint),d/'batch_check.json')
 model.train();micro=6
 initial=fingerprint(model)
 identity=hashlib.sha256((initial+hashlib.sha256((R/'selected_ids/selected.npz').read_bytes()).hexdigest()+hashlib.sha256((R/'configs/protocol.json').read_bytes()).hexdigest()+('pilot' if args.smoke else 'epoch')).encode()).hexdigest()
 if not args.smoke and not (d/'base_dev.json').exists():
  model.eval()
  with torch.inference_mode():
   baseline=torch.zeros(2,device='cuda',dtype=torch.float64)
   for i,pos in dev[rank::3]:
    row=get(dbs[i],pos);baseline[0]+=loss_sum(row,base,p);baseline[1]+=row['gt_tokens']
   sync_sum(baseline)
   if rank==0:atomic_json(dict(n=len(dev),gt_tokens=int(baseline[1]),nll=float(baseline[0]/baseline[1])),d/'base_dev.json')
  dist.barrier();model.train()
 param_storages={v.untyped_storage().data_ptr() for v in model.parameters()}
 def pack_tensor(v):
  if v.is_cuda and v.numel()*v.element_size()>=1024**2 and v.untyped_storage().data_ptr() not in param_storages:
   return (v.device,v.detach().cpu())
  return v
 def unpack_tensor(v):return v[1].to(v[0]) if isinstance(v,tuple) else v
 params=[v for v in model.parameters() if v.requires_grad];opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.,fused=True)
 sched=get_cosine_schedule_with_warmup(opt,math.ceil(.03*steps),steps);state=d/'state.pt';start=0
 torch.manual_seed(42+rank);torch.cuda.manual_seed(42+rank);log=d/'steps.jsonl'
 if state.exists():
  ck=torch.load(state,map_location='cpu',weights_only=False)
  assert ck['identity']==identity;set_peft_model_state_dict(model,ck['weights']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
  torch.cuda.set_rng_state(ck['rng'][rank][0]);torch.set_rng_state(ck['rng'][rank][1]);start=ck['step']
  if rank==0:
   with log.open('r+b') as f:f.truncate(ck['offset'])
  del ck
 with (log.open('ab') if rank==0 else contextlib.nullcontext()) as f:
  for step in range(start,steps):
   batch=order[step*16:(step+1)*16];mass=sum(index[k][2] for k in batch)
   loads=[0]*3;work=[[] for _ in range(3)]
   for pos in sorted(batch,key=lambda k:-index[k][1]):
    dst=loads.index(min(loads));work[dst].append(pos);loads[dst]+=index[pos][1]
   tic=time.monotonic();loss=torch.zeros((),device='cuda')
   rng=torch.cuda.get_rng_state()
   while True:
    try:
     cursor=0;local=work[rank]
     while cursor<len(local):
      size=1;longest=index[local[cursor]][1]
      while size<micro and cursor+size<len(local) and (size+1)*longest<=14000 and index[local[cursor+size]][1]>=longest*.7:
       size+=1
      rows=[get(dbs[index[pos][0]],pos) for pos in local[cursor:cursor+size]]
      ctx=torch.autograd.graph.saved_tensors_hooks(pack_tensor,unpack_tensor) if longest>=18000 else contextlib.nullcontext()
      with ctx:
       val=batch_loss_sum(rows,base,p);(val/mass).backward()
      loss+=val.detach();del val;cursor+=size
     break
    except torch.cuda.OutOfMemoryError:
     if micro==1:raise
     opt.zero_grad(set_to_none=True);loss.zero_();micro=max(1,micro//2);torch.cuda.set_rng_state(rng)
    torch.cuda.empty_cache()
   for param in params:
    if param.grad is None:param.grad=torch.zeros_like(param)
   flat=torch._utils._flatten_dense_tensors([v.grad for v in params]);sync_sum(flat)
   for param,grad in zip(params,torch._utils._unflatten_dense_tensors(flat,[v.grad for v in params])):param.grad.copy_(grad)
   del flat
   norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);lr=opt.param_groups[0]['lr'];opt.step();opt.zero_grad(set_to_none=True);sched.step();sync_sum(loss)
   if rank==0:f.write((json.dumps(dict(step=step+1,positions=batch,keys=[index[k][3] for k in batch],tokens=mass,loss=float(loss)/mass,grad_norm=float(norm),lr=lr,local_micro_limit=micro,wall_s=time.monotonic()-tic))+'\n').encode());f.flush()
   if step%16==0 or step+1==steps:
    states=[None]*3;dist.all_gather_object(states,(torch.cuda.get_rng_state(),torch.get_rng_state()))
    if rank==0:
     os.fsync(f.fileno());save(dict(identity=identity,step=step+1,offset=f.tell(),weights=get_peft_model_state_dict(model),opt=opt.state_dict(),sched=sched.state_dict(),rng=states),state)
     atomic_json(dict(committed=step+1,total_steps=steps,samples=min(16*(step+1),len(order))),d/'progress.json')
    dist.barrier()
 if rank==0:
  assert fingerprint(model)!=initial,'LoRA parameters did not change'
  model.save_pretrained(d/'adapter',safe_serialization=True)
 dist.barrier();model.eval();ref=get(dbs[dev[0][0]],dev[0][1]) if dev else get(dbs[index[order[0]][0]],order[0])
 before=probe(ref,base,p) if rank==0 else None
 del model,base,opt,params,sched;torch.cuda.empty_cache()
 model,base=initialize(adapter=d/'adapter');model.eval()
 with torch.inference_mode():
  mass=torch.zeros(2,device='cuda',dtype=torch.float64)
  for i,pos in dev[rank::3]:
   row=get(dbs[i],pos);mass[0]+=loss_sum(row,base,p);mass[1]+=row['gt_tokens']
  sync_sum(mass)
  if rank==0:
   after=probe(ref,base,p);assert before['tokens']==after['tokens']
   coverage=[k for line in log.open() for k in json.loads(line)['positions']];assert coverage==order and len(set(coverage))==len(order)
   with (d/'adapter/adapter_model.safetensors').open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
   atomic_json(dict(coverage=len(order),updates=steps,adapter_sha256=h,dev_count=len(dev),dev_nll=float(mass[0]/mass[1]) if mass[1] else None,reload_probe=after),d/'done.json')
 dist.barrier()
if __name__=='__main__':
 if '--smoke' not in __import__('sys').argv and not (R/'pilot_sft/done.json').exists():
  main(True)
  import gc
  gc.collect();torch.cuda.empty_cache();dist.barrier()
 main();dist.destroy_process_group()
