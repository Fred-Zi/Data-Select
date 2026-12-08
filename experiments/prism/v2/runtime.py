import sys,pathlib,json,os,torch,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));from common import native,encode,processor,dump,quota
CFG=json.loads((ROOT/'configs/v2/run.json').read_text())
def records():
 out={}
 for f in (ROOT/'manifests/public_seed42_v2').glob('*.jsonl'):
  if f.name=='partition.jsonl':continue
  for line in f.open():
   try:r=json.loads(line);out[r['record_key']]=r
   except ValueError:continue
 return out

def base_model():
 from transformers import Qwen3VLForConditionalGeneration
 return Qwen3VLForConditionalGeneration.from_pretrained(ROOT/'artifacts/Qwen',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
def lora_model():
 from peft import LoraConfig,get_peft_model
 m=base_model();targets=[n for n,x in m.named_modules() if isinstance(x,torch.nn.Linear) and 'language_model' in n]
 m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,task_type='CAUSAL_LM'));m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});m.enable_input_require_grads();m.config.use_cache=False
 assert not any('visual' in n for n,p in m.named_parameters() if p.requires_grad)
 return m

def chunk_loss(model,batch,chunk=128):
 from torch.utils.checkpoint import checkpoint
 core=model.get_base_model() if hasattr(model,'get_base_model') else model
 labels=batch['labels'];inputs={k:v for k,v in batch.items() if k!='labels'};out=core.model(**inputs,use_cache=False);hidden=out.last_hidden_state[:,:-1];targets=labels[:,1:];valid=targets!=-100;h=hidden[valid];y=targets[valid];losses=[]
 def ce(x,yy):return torch.nn.functional.cross_entropy(core.lm_head(x).float(),yy,reduction='sum')
 for i in range(0,len(y),chunk):
  if torch.is_grad_enabled():losses.append(checkpoint(ce,h[i:i+chunk],y[i:i+chunk],use_reentrant=False))
  else:losses.append(ce(h[i:i+chunk],y[i:i+chunk]))
 return torch.stack(losses).sum()/len(y)
