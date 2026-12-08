"""Only prompts, original image bytes and model weights enter this process."""
import hashlib,json,os,re,shutil,time,sys
from pathlib import Path
import torch,transformers,peft
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from peft import PeftModel
R=Path(__file__).resolve().parent
T=Path(os.environ["SF_TRAIN_ROOT"])
BASE=T/'models/Qwen3-VL-8B-Instruct'
ADAPTER=T/'combined/adapters/mixed/197783/sft/adapter'
CAP={'chart600':4096,'chart1800':4096,'plot':4096,'chem':2048,'web':8192,'svg':8192}
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False));t.replace(p)
def output(r):return R/'predictions'/r['split']/(r['id']+'.prediction.json')
lock=json.loads((R/'input_lock.json').read_bytes())
assert sha((ADAPTER/'adapter_model.safetensors').read_bytes())==lock['adapter_sha256']
torch.manual_seed(42)
processor=AutoProcessor.from_pretrained(BASE,local_files_only=True)
processor.tokenizer.padding_side='left'
model=PeftModel.from_pretrained(Qwen3VLForConditionalGeneration.from_pretrained(BASE,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True),ADAPTER).eval()
eos=model.generation_config.eos_token_id
eos={eos} if isinstance(eos,int) else set(eos)
pad=processor.tokenizer.pad_token_id
settings=dict(base='Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',adapter=lock['adapter_sha256'],torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,gpu=torch.cuda.get_device_name(),dtype='bf16',greedy=True,seed=42,context=16384,caps=CAP,processor=processor.image_processor.to_dict(),fingerprints=lock['splits'],attention='sdpa',generation_script_sha=sha(Path(__file__).read_bytes()))
cache=sha(json.dumps(settings,sort_keys=True,default=str).encode())
settings_file=R/'settings.json'
if settings_file.exists():assert json.loads(settings_file.read_text())['cache']==cache
save(settings_file,dict(cache=cache,settings=settings))
rows={b:json.loads((R/'generation'/(b+'.json')).read_bytes()) for b in CAP}
pilots={}
for b,rr in rows.items():
 if b.startswith('chart'):
  pilots[b]=[next(r for r in rr if r['id'].startswith('bar_')),rr[0]]
 elif b=='web':
  pilots[b]=[next(r for r in rr if r['id']=='117'),rr[0]]
 else:pilots[b]=rr[:2]
save(R/'pilots.json',{b:[r['id'] for r in rr] for b,rr in pilots.items()})
def done(r):
 f=output(r)
 if not f.exists():return False
 assert json.loads(f.read_bytes())['cache']==cache
 return True
@torch.inference_mode()
def infer(batch):
 if shutil.disk_usage(R).free<20*2**30:raise RuntimeError('20 GiB reserve')
 start=time.time();texts=[];images=[]
 for r in batch:
  file=R/'generation/images'/r['image_sha']; assert sha(file.read_bytes())==r['image_sha']
  with Image.open(file) as im:images.append(im.convert('RGB'))
  txt={'type':'text','text':r['prompt']};img={'type':'image'}
  seq=[txt,img] if r['split'].startswith('chart') else [img,txt]
  texts.append(processor.apply_chat_template([{'role':'user','content':seq}],tokenize=False,add_generation_prompt=True))
 inp=processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
 width=inp.input_ids.shape[1];cap=CAP[batch[0]['split']]
 if width+cap>16384 and len(batch)>1:
  del inp
  for r in batch:infer([r])
  return
 limit=min(cap,16384-width)
 if limit<1:raise ValueError(('input exceeds context without truncation',batch[0]['id'],width))
 outputs=model.generate(**inp,do_sample=False,max_new_tokens=limit,use_cache=True,pad_token_id=pad)
 end=time.time()
 for j,r in enumerate(batch):
  ids=outputs[j,width:].tolist();stop=next((k+1 for k,v in enumerate(ids) if v in eos),len(ids))
  ids=ids[:stop]
  save(output(r),dict(id=r['id'],split=r['split'],cache=cache,model_sha=lock['adapter_sha256'],image_sha=r['image_sha'],prompt_sha=sha(r['prompt'].encode()),input_tokens=int(inp.attention_mask[j].sum()),grid=inp.image_grid_thw[j].tolist(),requested_cap=cap,effective_cap=limit,tokens=len(ids),token_ids=ids,text=processor.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),finish_reason='stop' if ids and ids[-1] in eos else 'length',batch_size=len(batch),batch_start=start,batch_end=end))
 print(batch[0]['split'],[r['id'] for r in batch],round(end-start,1),flush=True)
def run_batch(records):
 try:infer(records);return
 except torch.OutOfMemoryError:
  if len(records)==1:raise
 torch.cuda.empty_cache()
 h=len(records)//2;run_batch(records[:h]);run_batch(records[h:])
while True:
 pending=False;advanced=False
 for b in ('chem','chart600','plot','svg','web','chart1800'):
  if not (R/'gates'/(b+'.calibrated')).exists():pending=True;continue
  full=(R/'gates'/(b+'.full')).exists()
  planned=rows[b] if full else pilots[b]
  todo=[r for r in planned if not done(r)]
  if todo:
   pending=True;advanced=True
   batchsize=int(os.getenv('SF_GEN_BATCH','6')) if full else 2
   run_batch(todo[:batchsize])
  if not full:pending=True
 if not pending:break
 if not advanced:time.sleep(8)
save(R/'generation_done.json',{'time':time.time(),'cache':cache})
