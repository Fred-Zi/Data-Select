import io,pathlib,json,os,re,copy,hashlib,random,collections
ROOT=pathlib.Path(os.environ.get('BASELINE_WORKDIR',pathlib.Path(__file__).resolve().parents[1])).resolve()
CONFIG=json.loads((ROOT/'configs/run.json').read_text())
def dump(p,v):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def readrows(split='train'):
 p=ROOT/'manifests/public_seed42_v1'/f'{split}.jsonl';return [json.loads(l) for l in p.read_text().splitlines()]
def native(r):
 images=iter(r['images']);msgs=[];pil=[]
 # Public code answers can contain literal SVG/HTML <image> tags. Only map
 # native input-side markers when their count matches the native images list.
 input_markers=sum(m['content'].count('<image>') for m in r['messages'] if m['role'] in ['user','system'])
 if r['image_count'] and input_markers!=r['image_count']:raise ValueError(f'ambiguous_native_image_mapping:{input_markers}_markers:{r["image_count"]}_images')
 from PIL import Image
 for m in r['messages']:
  parts=re.split('(<image>)',m['content']) if r['image_count'] and m['role'] in ['user','system'] else [m['content']];content=[]
  for x in parts:
   if x=='<image>':
    p=next(images);assert p is not None;im=Image.open(io.BytesIO(p) if isinstance(p,bytes) else ROOT/p).convert('RGB');pil.append(im);content.append({'type':'image'})
   elif x:content.append({'type':'text','text':x})
  msgs.append({'role':m['role'],'content':content})
 assert next(images,None) is None,'unmatched images'
 assert len(pil)==r['image_count'],'missing image placeholder'
 return msgs,pil
def encode(proc,r,limit=32768):
 import torch
 msgs,images=native(r);assert msgs[-1]['role']=='assistant','last role not assistant'
 full=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
 prompt=proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
 kwargs={'images':images} if images else {}
 batch=proc(text=[full],return_tensors='pt',**kwargs); pre=proc(text=[prompt],return_tensors='pt',**kwargs)
 n=pre.input_ids.shape[1];assert torch.equal(batch.input_ids[:,:n],pre.input_ids),'assistant prefix mismatch'
 if batch.input_ids.shape[1]>limit:raise ValueError(f'length_exceeds_{limit}:{batch.input_ids.shape[1]}')
 labels=batch.input_ids.clone();labels[:,:n]=-100;assert (labels[:,1:]!=-100).any()
 batch['labels']=labels
 grid=batch.get('image_grid_thw');imask=batch.input_ids==151655
 if grid is not None:
  counts=grid.prod(-1)//4;assert int(counts.sum())==int(imask.sum());assert all(64<=int(x)<=1024 for x in counts)
 return batch,{'tokens':batch.input_ids.shape[1],'assistant_start':n,'supervised_tokens':int((labels!=-100).sum()),'image_tokens':int(imask.sum()),'grid':grid.tolist() if grid is not None else [],'roles':[m['role'] for m in msgs]}
def processor():
 from transformers import AutoProcessor
 return AutoProcessor.from_pretrained(ROOT/CONFIG['model_dir'],local_files_only=True,min_pixels=CONFIG['min_pixels'],max_pixels=CONFIG['max_pixels'])
def quota(counts,k):
 total=sum(counts.values());raw={g:n*k/total for g,n in counts.items()};q={g:int(x) for g,x in raw.items()}
 for g in sorted(raw,key=lambda g:(-(raw[g]-q[g]),str(g)))[:k-sum(q.values())]:q[g]+=1
 return q
