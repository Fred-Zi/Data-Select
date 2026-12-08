"""Independent read-only validation against source indices and near graph."""
from pathlib import Path
import json,sqlite3,hashlib,time
import numpy as np
from runtime import atomic_json,update_protocol
R=Path('/storage/zjs');G=R/'data/manifests/global_v2';O=G/'frozen_20261030'

def main():
 start=time.time();report=json.loads((O/'manifest.json').read_text());p=O/'split.sqlite'
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==report['database_sha256']
 d=sqlite3.connect(f'file:{p}?mode=ro',uri=True);d.execute('ATTACH DATABASE ? AS old',(str(G/'exact_groups.sqlite'),));d.execute('ATTACH DATABASE ? AS near',(str(G/'near_v1/image_members.sqlite'),))
 checks={}
 checks['all_source_records_preserved']=d.execute('SELECT COUNT(*) FROM old.samples o LEFT JOIN samples s USING(record_key) WHERE s.id IS NULL').fetchone()[0]==0 and d.execute('SELECT COUNT(*) FROM samples').fetchone()[0]==2311082
 checks['one_split_per_final_group']=d.execute('SELECT COUNT(*) FROM (SELECT group_id FROM samples GROUP BY group_id HAVING COUNT(DISTINCT split)>1)').fetchone()[0]==0
 checks['exact_code_image_groups_preserved']=d.execute('SELECT COUNT(*) FROM (SELECT o.group_id FROM old.samples o JOIN samples s USING(record_key) GROUP BY o.group_id HAVING COUNT(DISTINCT s.group_id)>1)').fetchone()[0]==0
 graph=np.load(G/'near_v1/hash_components.npz');lookup={f'{int(h):016x}':(int(c),int(n)) for h,c,n in zip(graph['phash'],graph['component'],graph['min_benchmark_hamming'])}
 first={};violations=0;quarantine_violations=0;rows=0
 for h,g,split in d.execute('SELECT i.phash,s.group_id,s.split FROM near.images i JOIN samples s USING(record_key)'):
  component,dist=lookup[h]
  if component not in first:first[component]=g
  elif first[component]!=g:violations+=1
  if dist<=8 and split!='benchmark_quarantine':quarantine_violations+=1
  rows+=1
 checks['all_input_images_checked']=rows==1980201
 checks['radius4_near_components_preserved']=violations==0
 checks['every_radius8_candidate_quarantined']=quarantine_violations==0
 checks['no_overlength_train_eligibility']=d.execute('SELECT COUNT(*) FROM samples WHERE training_eligible=1 AND (full_tokens>32768 OR full_tokens<=prefill_tokens OR prefill_tokens<=0)').fetchone()[0]==0
 bad=0
 for s in json.loads((R/'res/selection_v2/visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples']:
  key=f'{s["dataset"]}:{Path(s["source"]).stem}:{s["row_index"]}';split=d.execute('SELECT split FROM samples WHERE record_key=?',(key,)).fetchone()[0]
  bad+=split not in ('audit_only','benchmark_quarantine')
 checks['all_200_diagnostics_reserved']=bad==0
 checks['sqlite_integrity']=d.execute('PRAGMA quick_check').fetchone()[0]=='ok'
 # Record the largest conservative component instead of hiding overgrouping.
 large=d.execute('SELECT group_id,split,COUNT(*) FROM samples GROUP BY group_id ORDER BY COUNT(*) DESC LIMIT 5').fetchall();d.close()
 result=dict(state='passed' if all(checks.values()) else 'failed',checks=checks,input_images_checked=rows,near_component_violations=violations,benchmark_quarantine_violations=quarantine_violations,largest_components=large,limitations=['pHash components are conservative visual similarity, not proven content duplicates','authoritative source projects unavailable; no project-disjoint guarantee','large chained components are excluded together and reduce retained data'],elapsed_seconds=time.time()-start)
 atomic_json(R/'res/selection_v2/reports/final_split_validation.json',result)
 update_protocol('quality_gates',dict(global_split_frozen=result['state']=='passed'))
 assert result['state']=='passed',result
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
