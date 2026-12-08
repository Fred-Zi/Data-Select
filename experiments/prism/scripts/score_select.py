import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import torch,numpy as np,sys,importlib.util
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import cdist
np.random.seed(42);torch.set_num_threads(8)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prism=module('prism',ROOT/'sources/PRISM/data_selection/utils.py');scal=module('scal',ROOT/'sources/ScalSelect/scripts/cur.py')
assert (ROOT/'artifacts/self_filter_warmup/score_net.pt').exists(),'Self-Filter warmup required'
assert len(json.loads((ROOT/'artifacts/self_filter_warmup/steps.json').read_text()))==3,'expected 3 smoke warmup updates'
methods=['PRISM-v5-Controlled','ScalSelect-Controlled','DataTailor-Fixed-Controlled','Self-Filter-CLIP-warmup3-Controlled']
allselected={m:[] for m in methods};stats={};proof={}
for source in ['JanusCode','VinciCoder']:
 rows=json.loads((ROOT/'manifests'/f'{source}_train_40.json').read_text()); rows=[r for r in rows if r['encoding']['smoke4096']];fs={};support={};scores={m:{} for m in methods}
 for r in rows:
  key=r['record_key'];st=json.loads((ROOT/'artifacts/features'/f'{key}.json').read_text());fs[key]=torch.load(ROOT/'artifacts/features'/f'{key}.pt',weights_only=True,map_location="cpu");support[key]=st['support']
 pp=[r for r in rows if support[r['record_key']]['PRISM']]
 if len(pp)>1:
  x=torch.stack([fs[r['record_key']]['prism'] for r in pp]);s=prism.pearson_style_redundancy_scores(x,chunk_size=7,device='cpu');g=x-x.mean(0);g=g/g.norm(dim=1,keepdim=True).clamp_min(1e-12);pair=g@g.T;explicit=(pair.sum(1)-pair.diag())/(len(x)-1);err=float((s-explicit).abs().max());assert err<1e-5
  ids=[r['record_key'] for r in pp];a=sorted(range(len(s)),key=lambda i:(float(s[i]),ids[i]));b=sorted(range(len(s)),key=lambda i:(float(explicit[i]),ids[i]));assert a==b;proof[source]={'prism_max_abs_error':err,'ranking_ids_match':True,'N':len(x)}
  scores[methods[0]].update({r['record_key']:float(v) for r,v in zip(pp,s)})
 ss=[r for r in rows if support[r['record_key']]['ScalSelect']]
 if len(ss)>1:
  x=np.stack([fs[r['record_key']]['scal'].numpy() for r in ss]);v=scal.cur_row_selection(x,[r['record_key'] for r in ss]);scores[methods[1]].update({s['sample_id']:s['importance'] for s in v['sample_scores']})
 # Exact Ward and pairwise within this small pool only. No N*N allocation permitted above 10k.
 assert len(rows)<=10000
 original={};fixed={};components={};taskweights={}
 for task in sorted({r['task'] for r in rows}):
  rr=[r for r in rows if r['task']==task];x=np.stack([fs[r['record_key']]['last'].numpy() for r in rr]);info=np.array([fs[r['record_key']]['info'] for r in rr]);tau=np.array([fs[r['record_key']]['tau'] for r in rr]);taskweights[task]=len(rr)*tau.mean()**2
  labels=fcluster(linkage(x,method='ward'),t=.1*linkage(x,method='ward')[-1,2],criterion='distance') if len(rr)>1 else np.ones(1);centers={c:x[labels==c].mean(0) for c in set(labels)};u=np.zeros(len(rr));rep=np.zeros(len(rr))
  for c,center in centers.items():
   ix=np.flatnonzero(labels==c);d=cdist(x[ix],x[ix]);den=d.sum()/len(ix)
   with np.errstate(invalid='ignore',divide='ignore'):u[ix]=(d@info[ix])/den
   others=[v for k,v in centers.items() if k!=c];rel=np.mean([np.exp(np.dot(center,b)/np.linalg.norm(center)/np.linalg.norm(b)) for b in others]) if others else np.nan;rep[ix]=rel*info[ix]
  rank=lambda a:np.argsort(np.argsort(a,kind='stable'),kind='stable')/len(a)
  rounds=np.array([sum(m['role']=='assistant' for m in r['messages']) for r in rr]);fixedscore=(rank(info)*rounds+rank(np.nan_to_num(u))+rank(np.nan_to_num(rep)))/(rounds+2)
  for i,r in enumerate(rr):
   key=r['record_key'];original[key]={'informativeness':float(info[i]),'uniqueness':float(u[i]) if np.isfinite(u[i]) else None,'representativeness':float(rep[i]) if np.isfinite(rep[i]) else None};fixed[key]=float(fixedscore[i])
 scores[methods[2]]=fixed;K=int(np.floor(len(rows)*.1+.5));raw={t:K*w/sum(taskweights.values()) for t,w in taskweights.items()};dump(ROOT/'scores'/f'{source}_DataTailor-original.json',{'components':original,'task_quota_before_floor':raw,'actual_floor_sum':sum(int(v) for v in raw.values()),'budget_K':K,'note':'original NaN serialized null; original floor losses retained, no valid original ranking claimed'})
 # Official CLIP difficulty direction and nearest penalty. Score net has only 3 warmup updates.
 weight=ROOT/'artifacts/self_filter_warmup/score_net.pt'
 if weight.exists():
  net=torch.nn.Linear(1536,1,bias=False);net.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"));rr=[r for r in rows if support[r['record_key']]['Self-Filter']];xx=torch.stack([torch.load(ROOT/'artifacts/features'/f'{r["record_key"]}.clip.pt',weights_only=True,map_location="cpu") for r in rr]);s=-net(xx).detach().flatten().numpy();scores[methods[3]].update({r['record_key']:float(v) for r,v in zip(rr,s)})
 groups=collections.defaultdict(list)
 for r in rows:
  key=r['record_key'];g=(r['task'],r['image_count'],tuple(support[key][m] for m in ['PRISM','ScalSelect','DataTailor','Self-Filter']));groups[g].append(r)
 qs=quota({g:len(rr) for g,rr in groups.items()},K);stats[source]={'N_smoke4096':len(rows),'K':K,'support':{m:sum(support[r['record_key']][m] for r in rows) for m in ['PRISM','ScalSelect','DataTailor','Self-Filter']},'quotas':{str(g):q for g,q in qs.items()}}
 for method in methods:
  chosen=[];scoremap=scores[method];fallback=[];ranktrace=[]
  for g,rr in sorted(groups.items()):
   if method==methods[3] and weight.exists() and all(r['record_key'] in scoremap for r in rr):
    pending={r['record_key']:scoremap[r['record_key']] for r in rr};ordered=[];feat={r['record_key']:torch.load(ROOT/'artifacts/features'/f'{r["record_key"]}.clip.pt',weights_only=True,map_location="cpu").numpy() for r in rr}
    while pending:
     key=min(pending,key=lambda k:(-pending[k],k));difficulty=pending.pop(key);ordered.append(next(r for r in rr if r['record_key']==key));a=feat[key];neighbors=sorted(pending,key=lambda k:(-np.dot(a,feat[k])/np.linalg.norm(a)/np.linalg.norm(feat[k]),k))[:10]
     for k in neighbors:pending[k]-=difficulty*(np.dot(a,feat[k])/np.linalg.norm(a)/np.linalg.norm(feat[k]))**2
    # Small strata require min(10,remaining), explicitly a boundary repair.
   else:ordered=sorted(rr,key=lambda r:((scoremap[r['record_key']] if method==methods[0] else -scoremap[r['record_key']]) if r['record_key'] in scoremap else 0,r['record_key']))
   ranktrace.append({'stratum':str(g),'quota':qs[g],'ranked_ids':[r['record_key'] for r in ordered]});chosen+=ordered[:qs[g]]
   if not all(r['record_key'] in scoremap for r in rr):fallback.extend(r['record_key'] for r in ordered[:qs[g]])
  dump(ROOT/'scores'/f'{source}_{method}.json',{'stratum_rankings':ranktrace,'scores':[{'record_key':r['record_key'],'score':scoremap.get(r['record_key']),'NA':r['record_key'] not in scoremap} for r in rows],'fallback_selected_ids':fallback,'fallback':'record_key ascending in frozen unsupported stratum','ties':'record_key ascending','direction':'ascending redundancy' if method==methods[0] else 'descending','ranking_trained':False if method==methods[3] else None});allselected[method]+=chosen
for m,rows in allselected.items():dump(ROOT/'selected_ids'/f'{m}.json',{'method':m,'records':rows,'N_K':stats,'label':'Qwen3VL adaptation; common task/modality/support quotas; smoke4096','self_filter_fix':'min(10,remaining) neighbors inside controlled strata' if m==methods[3] else None})
dump(ROOT/'scores/validation.json',proof);dump(ROOT/'scores/pool_summary.json',stats)
