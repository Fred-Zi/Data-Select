"""Immutable observed-identity split: exact code/image + radius4 image graph.
Conservative benchmark radius8 quarantine and audit-only groups; no source edits.
Project identity is unavailable in released metadata, explicitly not inferred
from shared asset domains, task names or parquet partitions.
"""
from pathlib import Path
import json,sqlite3,hashlib,time
from array import array
from collections import Counter,defaultdict
import numpy as np
from runtime import atomic_json,update_protocol
R=Path('/storage/zjs');G=R/'data/manifests/global_v2';O=G/'frozen_20261030';REPORT=R/'res/selection_v2/reports/final_global_split.json'

def main():
 start=time.time();O.mkdir(exist_ok=True);destination=O/'split.sqlite'
 if destination.exists():raise ValueError('Frozen split exists; never overwrite')
 assert json.loads((R/'res/selection_v2/reports/near_group_validation.json').read_text())['state']=='passed'
 progress=lambda stage,**kw:atomic_json(REPORT,dict(state=stage,elapsed_seconds=time.time()-start,**kw))
 source=sqlite3.connect(f'file:{G}/exact_groups.sqlite?mode=ro',uri=True)
 n=source.execute('SELECT COUNT(*) FROM samples').fetchone()[0];assert n==2311082
 parent=array('I',range(n))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parent[max(a,b)]=min(a,b)
 for i,root in source.execute('SELECT id,group_id FROM samples ORDER BY id'):union(i,root)
 graph=np.load(G/'near_v1/hash_components.npz');hashes=graph['phash'];components=graph['component'];nearest=graph['min_benchmark_hamming']
 lookup={f'{int(h):016x}':i for i,h in enumerate(hashes)};representative=np.full(len(hashes),-1,dtype=np.int32);quarantine_ids=set()
 source.execute('ATTACH DATABASE ? AS near',(str(G/'near_v1/image_members.sqlite'),))
 progress('joining_all_input_near_components')
 image_rows=0
 for i,h in source.execute('SELECT s.id,i.phash FROM near.images i JOIN samples s ON s.record_key=i.record_key'):
  idx=lookup[h];component=int(components[idx]);old=int(representative[component])
  if old<0:representative[component]=i
  else:union(i,old)
  if nearest[idx]<=8:quarantine_ids.add(i)
  image_rows+=1
 # Exact benchmark code/image matches are independent of pHash screening.
 for (i,) in source.execute("SELECT DISTINCT id FROM benchmark_hits WHERE kind IN ('code_exact','image_exact')"):quarantine_ids.add(i)
 quarantine_roots={find(i) for i in quarantine_ids};audit_roots=set();audit_keys=set()
 audit=json.loads((R/'res/selection_v2/visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples']
 for s in audit:
  key=f'{s["dataset"]}:{Path(s["source"]).stem}:{s["row_index"]}';audit_keys.add(key)
  row=source.execute('SELECT id FROM samples WHERE record_key=?',(key,)).fetchone();assert row; audit_roots.add(find(row[0]))
 progress('loading_exact_lengths',image_rows=image_rows,benchmark_candidate_records=len(quarantine_ids))
 partial=O/'split.sqlite.partial'
 if partial.exists():partial.unlink()
 out=sqlite3.connect(partial);out.execute('PRAGMA journal_mode=OFF');out.execute('PRAGMA synchronous=OFF')
 out.execute('CREATE TABLE lengths(record_key TEXT PRIMARY KEY,prefill_tokens INTEGER,full_tokens INTEGER,scal_causal INTEGER,status TEXT)')
 for dataset in ('janus','vinci'):
  for p in sorted((R/'data/manifests/lengths_v2'/dataset).glob('*.sqlite')):
   lengths=sqlite3.connect(f'file:{p}?mode=ro',uri=True)
   out.executemany('INSERT INTO lengths VALUES(?,?,?,?,?)',lengths.execute('SELECT record_key,prefill_tokens,full_tokens,scal_causal_order_possible,status FROM lengths'));lengths.close()
  out.commit()
 assert out.execute('SELECT COUNT(*) FROM lengths').fetchone()[0]==n
 out.execute('CREATE TABLE samples(id INTEGER PRIMARY KEY,record_key TEXT UNIQUE,sample_id TEXT,dataset TEXT,task TEXT,source TEXT,row_index INTEGER,image_count INTEGER,group_id INTEGER,split TEXT,full_tokens INTEGER,prefill_tokens INTEGER,scal_native_supported INTEGER,training_eligible INTEGER,eligibility_reason TEXT,source_partition TEXT)')
 out.execute('ATTACH DATABASE ? AS original',(str(G/'exact_groups.sqlite'),));out.execute('ATTACH DATABASE ? AS contracts',(str(G/'training_contracts.sqlite'),))
 counts=Counter();groups=Counter();cross={};updates=[];eligibility=Counter();root_split={};root_key={};heldout_task=Counter();rows=0
 progress('writing_final_rows')
 query='SELECT s.id,s.record_key,s.sample_id,s.dataset,s.task,s.source,s.row_index,s.image_count,l.full_tokens,l.prefill_tokens,l.scal_causal,l.status,c.valid,s.source_partition FROM original.samples s JOIN lengths l ON l.record_key=s.record_key JOIN contracts.contracts c ON c.record_key=s.record_key ORDER BY s.id'
 for i,key,sid,dataset,task,src,ri,images,full,pre,scal,lstatus,valid,partition in out.execute(query):
  root=find(i);groups[root]+=1;cross[root]=cross.get(root,0)|(1 if dataset=='janus' else 2)
  if root not in root_key:root_key[root]=key
  if root not in root_split:
   if root in quarantine_roots:split='benchmark_quarantine'
   elif root in audit_roots:split='audit_only'
   else:
    b=int.from_bytes(hashlib.sha256(('observed-global-group-seed42:'+root_key[root]).encode()).digest()[:8],'big')%10000
    split='test' if b<100 else 'dev' if b<200 else 'train'
   root_split[root]=split
  split=root_split[root]
  reason='eligible' if valid and lstatus=='counted' and 0<pre<full<=32768 else 'over_32768' if full>32768 else 'invalid_contract_or_length'
  eligible=int(reason=='eligible');eligibility[(dataset,reason)]+=1;counts[(dataset,split)]+=1;heldout_task[(dataset,task,split)]+=1
  updates.append((i,key,sid,dataset,task,src,ri,images,root,split,full,pre,int(bool(images and scal)),eligible,reason,partition));rows+=1
  if len(updates)>=10000:out.executemany('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',updates);updates.clear()
 if updates:out.executemany('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',updates)
 assert rows==n
 out.execute('CREATE INDEX final_group ON samples(group_id)');out.execute('CREATE INDEX final_split ON samples(split,dataset,training_eligible)');out.execute('CREATE INDEX sample_id_lookup ON samples(sample_id)');out.commit()
 # Test all actual group/record invariants before publishing/freeze.
 assert out.execute('SELECT COUNT(*) FROM (SELECT group_id FROM samples GROUP BY group_id HAVING COUNT(DISTINCT split)>1)').fetchone()[0]==0
 assert out.execute("SELECT COUNT(*) FROM samples WHERE record_key IN (%s) AND split IN ('train','test')"%','.join('?'*len(audit_keys)),list(audit_keys)).fetchone()[0]==0
 assert out.execute("SELECT COUNT(*) FROM samples WHERE training_eligible=1 AND (full_tokens>32768 OR full_tokens<=prefill_tokens)").fetchone()[0]==0
 pools={};eligrows={}
 for dataset in ('janus','vinci'):
  pool=out.execute("SELECT COUNT(*) FROM samples WHERE dataset=? AND split='train' AND training_eligible=1",(dataset,)).fetchone()[0];pools[dataset]=dict(train_candidate_N=pool,budget_10_percent=pool//10)
  for split,count in out.execute('SELECT split,COUNT(*) FROM samples WHERE dataset=? AND training_eligible=1 GROUP BY split',(dataset,)):eligrows[f'{dataset}/{split}']=count
 per_task=[]
 for dataset,task in out.execute('SELECT DISTINCT dataset,task FROM samples ORDER BY dataset,task'):
  per_task.append(dict(dataset=dataset,task=task,counts={s:dict(raw=n,eligible=e) for s,n,e in out.execute('SELECT split,COUNT(*),SUM(training_eligible) FROM samples WHERE dataset=? AND task=? GROUP BY split',(dataset,task))}))
 out.close();source.close();partial.replace(destination)
 # Publish identities without copying image/code payloads. Hash DB once on CPU.
 digest=hashlib.file_digest(destination.open('rb'),'sha256').hexdigest()
 report=dict(state='frozen_observed_identity_split',database=str(destination),database_sha256=digest,total_rows=n,all_input_image_rows=image_rows,global_groups=len(groups),largest_group=max(groups.values()),cross_source_groups=sum(v==3 for v in cross.values()),raw_split_counts={f'{d}/{s}':v for (d,s),v in sorted(counts.items())},eligible_split_counts=eligrows,eligibility_counts={f'{d}/{s}':v for (d,s),v in eligibility.items()},pools=pools,per_task=per_task,benchmark_policy='quarantine every global component touched by any input pHash <=8 from benchmark; conservative candidates, not confirmed contamination',benchmark_candidate_records=len(quarantine_ids),benchmark_quarantine_groups=len(quarantine_roots),audit_only_groups=len(audit_roots),heldout_policy='content representative hash; expected train/dev/test 98/1/1 by group, no group split; previous diagnostic groups excluded from formal tests and train',near_radius=4,source_project_identity_available=False,lineage_scope='released metadata provides task/category/asset URLs, not authoritative project identifiers; no project-disjoint claim; exact code/image and all-input image near components enforced',rare_task_warning='single/few-group tasks may lack dev/test coverage; do not report stable heldout estimates for absent strata',source_records_deleted=False,answers_truncated=False,checks=dict(total_rows=True,groups_disjoint=True,known_audit_groups_reserved=True,length_policy_consistent=True),elapsed_seconds=time.time()-start)
 atomic_json(O/'manifest.json',report);atomic_json(REPORT,report)
 update_protocol('quality_gates',dict(global_split_frozen=True))
 print(json.dumps(dict(state=report['state'],pools=pools,global_groups=len(groups),largest_group=max(groups.values()),elapsed_seconds=time.time()-start)),flush=True)
if __name__=='__main__':main()
