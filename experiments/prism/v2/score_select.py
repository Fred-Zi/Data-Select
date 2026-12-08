import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,json,collections,importlib.util,resource,argparse
import numpy as np,torch
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import cdist
from runtime import ROOT,CFG,records,dump,quota
torch.set_num_threads(8);np.random.seed(42)
ap=argparse.ArgumentParser();ap.add_argument('--scale',type=int,required=True);ap.add_argument('--exclude-self-filter',action='store_true',help='Schedule the three independent selectors while joint ranker learning is still active');args=ap.parse_args();scale=args.scale;assert scale in CFG['scales'],'Only explicitly budgeted40/1000/10000 pools are supported'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
prism=module('prism_official',ROOT/'sources/PRISM/data_selection/utils.py');cur=module('cur_official',ROOT/'sources/ScalSelect/scripts/cur.py');rr=records();FEATURE=ROOT/'artifacts/v2/features';OUT=ROOT/f'scores/v2/{scale}';SEL=ROOT/f'selected_ids/v2/{scale}';METHODS=['PRISM-v5-Controlled','ScalSelect-Controlled','DataTailor-Fixed-Controlled','Self-Filter-CLIP-warmup100-Controlled'];summary={}
RANK_METHODS=METHODS[:3] if args.exclude_self_filter else METHODS
net=None
if not args.exclude_self_filter:
 score_path=ROOT/'artifacts/v2/self_filter_warmup100/score_net.pt';assert score_path.exists(),'joint warmup must finish first'
 net=torch.nn.Linear(1536,1,bias=False);net.load_state_dict(torch.load(score_path,map_location='cpu',weights_only=True));net.eval()
def gram_leverage(x):
 # The official center/std/row-L2 preprocessing is used unchanged in float32.
 z=cur.preprocess_matrix(x);n,d=z.shape;wide=n<d
 if wide:g=np.zeros((n,n),dtype=np.float64)
 else:g=np.zeros((d,d),dtype=np.float64)
 if wide:
  for i in range(0,d,128):a=z[:,i:i+128].astype(np.float64);g+=a@a.T
 else:
  for i in range(0,n,128):a=z[i:i+128].astype(np.float64);g+=a.T@a
 ev,v=np.linalg.eigh(g);order=np.argsort(ev)[::-1];ev=np.maximum(ev[order],0);v=v[:,order];k=int(np.searchsorted(np.cumsum(ev)/ev.sum(),.9)+1)
 if wide:sc=(v[:,:k]**2).sum(1)
 else:
  sc=np.empty(n)
  for i in range(0,n,128):u=(z[i:i+128].astype(np.float64)@v[:,:k])/np.sqrt(ev[:k]);sc[i:i+128]=(u*u).sum(1)
 proof={'algorithm':'exact symmetric Gram eigendecomposition; block accumulation in float64; no randomized approximation','shape':list(x.shape),'gram_shape':list(g.shape),'retained_energy_rank':k,'preprocessing':'official center=True standardize=True row-L2=True'}
 if n<=1000:
  u,s,_=np.linalg.svd(z,full_matrices=False);kr=int(cur.select_k_singular_values(s,.9));ref=(u[:,:kr]**2).sum(1);proof.update(reference_k=kr,max_abs_error=float(abs(ref-sc).max()),reference='full official float32 SVD');assert k==kr and proof['max_abs_error']<1e-5
  # Preserve the official direct-SVD rounding for pilot and 1k ranking.
  sc=ref;proof['ranking_implementation']='official direct SVD; Gram independently checked'
 return sc,proof
for source in ['JanusCode','VinciCoder']:
 started=time.time();keys=json.loads((ROOT/f'manifests/public_seed42_v2/{source}_train_{scale}.json').read_text())['ids'];rows=[rr[k] for k in keys];fs={};support={};featuremeta={}
 for k in keys:
  st=json.loads((FEATURE/f'{k}.json').read_text());assert st['ok'],(k,st);fs[k]=torch.load(FEATURE/f'{k}.pt',weights_only=True,map_location='cpu');support[k]=st['support'];featuremeta[k]=st
  if support[k]['Self-Filter']:assert (FEATURE/f'{k}.clip.pt').exists(),k
 scores={m:{} for m in METHODS};proof={};timings={}
 t=time.time();ids=[k for k in keys if support[k]['PRISM']];x=torch.stack([fs[k]['prism'] for k in ids]);official32=prism.pearson_style_redundancy_scores(x,chunk_size=128,device='cpu');z=x.double();z=z-z.mean(0);z=z/z.norm(dim=1,keepdim=True).clamp_min(1e-12);p=(z@z.sum(0)-(z*z).sum(1))/max(1,len(ids)-1);scores[METHODS[0]]=dict(zip(ids,map(float,p)));official_error=float(abs(official32-p).max());assert official_error<1e-5;proof['prism_official_float32_max_abs_error']=official_error;proof['prism_precision']='FP64 accumulation of the same v5 corpus-centered normalized exact aggregate; official float32 implementation independently compared; no NxN matrix at 10k'
 if scale<=1000:
  pair=z@z.T;ref=(pair.sum(1)-pair.diag())/max(1,len(ids)-1);err=float(abs(ref-p).max());assert err<1e-12
  a=sorted(ids,key=lambda k:(scores[METHODS[0]][k],k));b=sorted(ids,key=lambda k:(float(ref[ids.index(k)]),k));proof['prism']={'max_abs_error':err,'ranking_ids_equal':a==b,'direction':'ascending redundancy','explicit_pairwise_N':len(ids)};assert a==b
 timings[METHODS[0]]=time.time()-t
 t=time.time();ids=[k for k in keys if support[k]['ScalSelect']]
 if len(ids)>1:
  x=np.stack([fs[k]['scal'].numpy() for k in ids]);vals,proof['scal_gram']=gram_leverage(x);scores[METHODS[1]]=dict(zip(ids,map(float,vals)))
  if scale==10000:
   _,proof['scal_tall_gram_validation']=gram_leverage(x[:320,:128])
   proof['scal_tall_gram_validation']['role']='numeric validation only on real feature submatrix; production ranking keeps all4096 dimensions'
 timings[METHODS[1]]=time.time()-t
 t=time.time();components={};fixed={};originalscores={};taskweights={};taskrecords={};nan_count=0
 for task in sorted({r['task'] for r in rows}):
  ids=sorted(k for k in keys if rr[k]['task']==task);taskrecords[task]=ids;x=np.stack([fs[k]['last'].numpy() for k in ids]);info=np.array([fs[k]['info'] for k in ids]);tau=np.array([fs[k]['tau'] for k in ids]);taskweights[task]=len(ids)*tau.mean()**2
  if len(ids)>1:tree=linkage(x,method='ward');labels=fcluster(tree,t=.1*tree[-1,2],criterion='distance')
  else:labels=np.ones(1)
  clusters=sorted(set(labels));centers=np.stack([x[labels==c].mean(0) for c in clusters]);norm=centers/np.linalg.norm(centers,axis=1,keepdims=True);rel=np.exp(norm@norm.T);np.fill_diagonal(rel,0);relevance=rel.sum(1)/(len(clusters)-1) if len(clusters)>1 else np.full(1,np.nan);u=np.zeros(len(ids));rep=np.zeros(len(ids))
  for j,c in enumerate(clusters):
   ix=np.flatnonzero(labels==c);distance=cdist(x[ix],x[ix]);den=distance.sum()/len(ix)
   with np.errstate(invalid='ignore',divide='ignore'):u[ix]=(distance@info[ix])/den
   rep[ix]=relevance[j]*info[ix]
  rounds=np.array([sum(m['role']=='assistant' for m in rr[k]['messages']) for k in ids]);orig_rank=lambda a:np.argsort(np.argsort(a))/len(a)
  fix_rank=lambda a:np.argsort(np.argsort(a,kind='stable'),kind='stable')/len(a)
  orig=(orig_rank(info)*rounds+orig_rank(u)+orig_rank(rep))/(rounds+2);fix=(fix_rank(info)*rounds+fix_rank(np.nan_to_num(u,nan=0.))+fix_rank(np.nan_to_num(rep,nan=0.)))/(rounds+2)
  for j,k in enumerate(ids):
   components[k]={'informativeness':float(info[j]),'uniqueness':float(u[j]) if np.isfinite(u[j]) else None,'representativeness':float(rep[j]) if np.isfinite(rep[j]) else None,'ward_cluster':int(labels[j]),'rounds':int(rounds[j]),'original_score_numpy_nan_rank':float(orig[j]),'fixed_score':float(fix[j])};nan_count+=int(not np.isfinite(u[j]) or not np.isfinite(rep[j]));fixed[k]=float(fix[j]);originalscores[k]=float(orig[j])
 scores[METHODS[2]]=fixed;K=scale//10;raw={task:K*w/sum(taskweights.values()) for task,w in taskweights.items()};originalids=[]
 for task,ids in taskrecords.items():originalids+=sorted(ids,key=lambda k:(-originalscores[k],k))[:int(raw[task])]
 dump(OUT/f'{source}_DataTailor-original.json',{'components':components,'NaN_records':nan_count,'task_quota_before_floor':raw,'actual_N':scale,'intended_K':K,'actual_K':len(originalids),'selected_ids':originalids,'status':'original arithmetic retained; undefined components rank via installed NumPy as official code; not a valid stable ranking when NaN present','differences':'official hardcoded LLaVA source blocks mapped to published source task; ratio 0.10; Qwen decoder35 raw pre-norm features'})
 dump(SEL/f'{source}_DataTailor-original-INVALID.json',{'selected_ids':originalids,'actual_K':len(originalids),'intended_K':K,'NaN_records':nan_count,'train_this_variant':False})
 nativeq=quota(taskweights,K);nativefixed=[];native_ranks=[]
 for task,ids in taskrecords.items():
  order=sorted(ids,key=lambda k:(-fixed[k],k));assert nativeq[task]<=len(order);nativefixed+=order[:nativeq[task]];native_ranks.append({'task':task,'quota':nativeq[task],'ranked_ids':order})
 assert len(nativefixed)==K
 dump(SEL/f'{source}_DataTailor-Fixed-NativeQuota.json',{'N':scale,'K':K,'selected_ids':nativefixed,'task_quotas':nativeq,'variant':'zero-distance/one-cluster NaN->0; stable component-rank ties by record_key; official N_task*mean(tau)^2 allocation with largest remainder instead of floor; not the common Controlled comparison','train_this_variant':False})
 dump(OUT/f'{source}_DataTailor-Fixed-NativeQuota.json',{'N':scale,'K':K,'scores':fixed,'stratum_rankings':native_ranks,'selected_ids':nativefixed,'components_file':f'{source}_DataTailor-original.json'})
 timings[METHODS[2]]=time.time()-t
 if not args.exclude_self_filter:
  t=time.time();clip={k:torch.load(FEATURE/f'{k}.clip.pt',weights_only=True,map_location='cpu').numpy() for k in keys if support[k]['Self-Filter']};ids=list(clip);xx=torch.from_numpy(np.stack([clip[k] for k in ids]));s=-net(xx).detach().flatten().numpy();scores[METHODS[3]]=dict(zip(ids,map(float,s)));timings[METHODS[3]]=time.time()-t
 # Hierarchical modality quota prevents all of the tiny image budget being lost to task rounding.
 modalities=collections.defaultdict(list)
 for r in rows:modalities[r['image_count']].append(r)
 mq=quota({m:len(v) for m,v in modalities.items()},K);groups=collections.defaultdict(list);q={}
 for modality,rs in sorted(modalities.items()):
  local=collections.defaultdict(list)
  for r in rs:
   k=r['record_key'];g=(modality,r['task'],tuple(support[k][m] for m in ['PRISM','ScalSelect','DataTailor','Self-Filter']));local[g].append(k);groups[g].append(k)
  q.update(quota({g:len(v) for g,v in local.items()},mq[modality]))
 assert sum(q.values())==K
 for method in RANK_METHODS:
  t=time.time();selected=[];fallback=[];trace=[];scoremap=scores[method]
  for g,ids in sorted(groups.items()):
   common_support=all(all(support[k].values()) for k in ids) and g[0]>0
   if not common_support:ordered=sorted(ids);adjusted=None;fallback+=ordered[:q[g]]
   elif method==METHODS[3] and all(k in scoremap for k in ids):
    pending=dict((k,scoremap[k]) for k in ids);ordered=[];f=np.stack([clip[k] for k in ids]);f=f/np.linalg.norm(f,axis=1,keepdims=True);indices={k:i for i,k in enumerate(ids)};adjusted={}
    while pending:
     k=min(pending,key=lambda k:(-pending[k],k));difficulty=pending.pop(k);ordered.append(k);adjusted[k]=difficulty;sims=f@f[indices[k]];near=sorted(pending,key=lambda v:(-float(sims[indices[v]]),v))[:min(10,len(pending))]
     for v in near:pending[v]-=difficulty*float(sims[indices[v]])**2
   else:ordered=sorted(ids,key=lambda k:((scoremap[k] if method==METHODS[0] else -scoremap[k]) if k in scoremap else 0,k));adjusted=None
   selected+=ordered[:q[g]]
   trace.append({'stratum':str(g),'quota':q[g],'common_algorithm_support':common_support,'ranked_ids':ordered,'selected_difficulty_after_penalties':adjusted if method==METHODS[3] else None})
  assert len(selected)==K and len(set(selected))==K;timings[method]+=time.time()-t
  previous_path=SEL/f'{source}_{method}.json'
  if previous_path.exists():assert json.loads(previous_path.read_text())['selected_ids']==selected,'Deterministic rerun changed previously trained selection IDs'
  dump(OUT/f'{source}_{method}.json',{'N':scale,'K':K,'method':method,'scores':[{'record_key':k,'score':scoremap.get(k),'NA':k not in scoremap} for k in keys],'stratum_rankings':trace,'selected_ids':selected,'fallback_selected_ids':fallback,'fallback_rule':CFG['fallback'],'ties':'record_key ascending; DataTailor equal-component ranks follow lexicographic record_key','direction':'ascending redundancy' if method==METHODS[0] else 'descending; Self-Filter uses sequential nearest penalties','seconds_scoring_and_ranking':timings[method],'variant':'Qwen adaptation, common hierarchical task/modality/support quotas; exact algorithms, no ANN/KMeans/randomized SVD','self_filter_notes':'100 joint warmup updates; formal CLIP 768+768, 77 text tokens only for features; nearest scan over unselected records, min(10,remaining) boundary repair' if method==METHODS[3] else None})
  dump(SEL/f'{source}_{method}.json',{'method':method,'source':source,'scale':scale,'N':scale,'K':K,'selected_ids':selected,'fallback_selected_ids':fallback,'quota':{str(g):v for g,v in q.items()},'score_file':str((OUT/f'{source}_{method}.json').relative_to(ROOT))})
 summary[source]={'N':scale,'K':K,'support':{m:sum(support[k][m] for k in keys) for m in ['PRISM','ScalSelect','DataTailor','Self-Filter']},'modality_quotas':mq,'proof':proof,'feature_seconds_sum':sum(featuremeta[k]['seconds'] for k in keys),'feature_peak_allocated':max(featuremeta[k]['peak_allocated'] for k in keys),'feature_tokens':sum(featuremeta[k]['meta']['tokens'] for k in keys),'scoring_seconds':timings,'seconds':time.time()-started,'max_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'original_datatailor_NaN':nan_count,'original_datatailor_K':len(originalids)}
 dump(OUT/'summary.json',summary);print(source,scale,json.dumps(summary[source]),flush=True)
