"""VinciCoder Table 3: independent benchmark manifests, resumable Qwen3-VL inference."""
import argparse,ast,hashlib,json,os,re,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import atomic_json
H=Path('/storage/zjs');R=H/'res/selection_v2/evaluation/vinci_table3_20261122';S=R/'sources';B=H/'data/benchmarks'; CM=B/'ChartMimic';D2=B/'Design2Code'
PREV=R.parent/'legacy_holdout_20261106/models'
MODELS={'focus_top':PREV/'vinci_focus_top_mid17_20_seed42_final','focus_bottom':PREV/'vinci_focus_bottom_mid17_20_seed42_final','random':PREV/'vinci_random10_seed42_final','official_full_sft':H/'modelhub/VinciCoder-8B-SFT'}
COUNTS={'chart600':600,'chart1800':1800,'web':484,'plot':100,'chem':128,'svg':1000}
def rd(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reserve():
 if shutil.disk_usage(R).free < 21*2**30:raise RuntimeError('20 GiB reserve')
def manifest(b):return R/'inputs'/(b+'.json')
def build(b):
 from PIL import Image
 rows=[]
 def add(i,img,prompt,ref):
  with Image.open(img) as im:im.verify()
  rows.append(dict(id=i,image=str(img),image_sha=digest(img),prompt=prompt,reference=ref))
 if b.startswith('chart'):
  d=CM/('dataset/direct_'+b[5:]);dim={x['idx']:(x['width'],x['height']) for x in map(json.loads,(CM/'dimentions_info.jsonl').read_text().splitlines())}
  q=rd(CM/'chart2code/prompts/DirectAgent/gpt-4-vision-preview.json')['instruction']
  for im in sorted(d.glob('*.png')):
   w,h=dim[im.stem]; add(im.stem,im,q.format(width=w,height=h),str(im.with_suffix('.py')))
 elif b=='web':
  q=''.join(ast.literal_eval(line.split('+=',1)[1].strip()) for line in (D2/'Design2Code/prompting/gpt4v.py').read_text().splitlines() if line.lstrip().startswith('direct_prompt +='))
  for ref in sorted((D2/'testset_final').glob('*.html')):add(ref.stem,ref.with_suffix('.png'),q,str(ref))
 elif b=='svg':
  for i,r in enumerate(rd(S/'svg-test.json')):
   if r['type']=='ISVGEN':add(str(i),R/'inputs/svg'/Path(r['image_path']).name,r['q_text'].replace('<image>','').strip(),r['a_text'])
 else:
  import pyarrow.parquet as pq
  q=next(ast.literal_eval(n.value) for n in ast.walk(ast.parse((S/'latex_scenario.py').read_text())) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BASE_PROMPT' for t in n.targets)) if b=='plot' else "Create a Python script that displays a visual representation of the molecule shown in the image. Utilize 'smiles = <SMILES string>' to define the smile and RDKit or Indigo for plot."
  d=R/'inputs'/b;d.mkdir(exist_ok=True)
  for r in pq.read_table(S/('plot.parquet' if b=='plot' else 'chemical.parquet')).to_pylist():
   i=str(r['num_id'] if b=='plot' else r['id']);assert '/' not in i;img=d/(i+'.png');img.write_bytes(r['image']['bytes']);add(i,img,q,r['structure'] if b=='plot' else r['code'])
 assert len(rows)==len({x['id'] for x in rows})==COUNTS[b] and all(r['prompt'] for r in rows)
 atomic_json(manifest(b),rows)
def generate(model,b):
 from PIL import Image
 from vllm import LLM,SamplingParams
 reserve();mp=MODELS[model]; rows=rd(manifest(b));assert len(rows)==COUNTS[b]
 d=R/'predictions'/model/b;d.mkdir(parents=True,exist_ok=True)
 lock=dict(model=str(mp),source=digest(mp/('merge_complete.json' if model!='official_full_sft' else 'model.safetensors.index.json')),manifest=digest(manifest(b)),cap={'web':8192,'plot':4096,'svg':8192,'chem':2048}.get(b,4096),temperature=0,seed=42,context=16384)
 if (d/'settings.json').exists():assert rd(d/'settings.json')==lock
 else:atomic_json(d/'settings.json',lock)
 todo=[r for r in rows if not (d/(r['id']+'.prediction.json')).exists()]
 if todo:
  llm=LLM(model=str(mp),dtype='bfloat16',max_model_len=16384,gpu_memory_utilization=.68,max_num_seqs=2,enforce_eager=True,seed=42,limit_mm_per_prompt={'image':1})
  tok=llm.get_tokenizer()
  for k in range(0,len(todo),2):
   reserve(); batch=todo[k:k+2];requests=[]
   for r in batch:
    img=Path(r['image']);assert digest(img)==r['image_sha']
    content=[{'type':'text','text':r['prompt']},{'type':'image'}] if b.startswith('chart') else [{'type':'image'},{'type':'text','text':r['prompt']}]
    requests.append(dict(prompt=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True),multi_modal_data={'image':Image.open(img).convert('RGB')}))
   outs=llm.generate(requests,SamplingParams(temperature=0,max_tokens=lock['cap']));assert len(outs)==len(batch)
   for r,o in zip(batch,outs):
    g=o.outputs[0];atomic_json(d/(r['id']+'.prediction.json'),dict(id=r['id'],text=g.text,finish_reason=g.finish_reason,tokens=len(g.token_ids)))
   print(b,k+len(batch),'/',len(todo),flush=True)
 assert len(list(d.glob('*.prediction.json')))==len(rows)
 atomic_json(d/'complete.json',dict(n=len(rows),settings=lock))
if __name__=='__main__':
 cmd,b,*args=sys.argv[1:]
 if cmd=='prepare':build(b)
 elif cmd=='generate':generate(args[0],b)
 else:raise ValueError(cmd)
