"""Joint all-input-image near graph input; never use target-render images.
Radius4 is conservative leakage grouping, not a duplicate-content label.
"""
from pathlib import Path
import json, sqlite3, time, subprocess, hashlib
import numpy as np
from runtime import atomic_json
R=Path('/storage/zjs');O=R/'data/manifests/global_v2/near_v1';REPORT=R/'res/selection_v2/reports/joint_near_groups.json'

def main():
 O.mkdir(exist_ok=True);start=time.time();path=O/'image_members.sqlite.partial'
 if path.exists():path.unlink()
 db=sqlite3.connect(path);db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
 db.execute('CREATE TABLE images(record_key TEXT,image_index INTEGER,phash TEXT,sha256 TEXT,width INTEGER,height INTEGER,PRIMARY KEY(record_key,image_index))')
 db.execute('CREATE TABLE lineage(record_key TEXT,key TEXT,kind TEXT,PRIMARY KEY(record_key,key))')
 # Asset URLs are NOT page/project identity. Current released indices expose
 # category, roles and prompt asset URLs, but no authoritative project field.
 counts={};buffer=[];missing=0;metadata_fields={}
 for dataset in ('janus','vinci'):
  n=0
  for marker in sorted((R/'data/manifests'/dataset/'files').glob('*.complete.json')):
   spec=json.loads(marker.read_text());src=sqlite3.connect(f'file:{spec["index"]}?mode=ro',uri=True)
   for ri,images,meta in src.execute('SELECT row_index,images_json,metadata_json FROM records ORDER BY row_index'):
    key=f'{dataset}:{Path(spec["source"]).stem}:{ri}';md=json.loads(meta)
    for k in md:metadata_fields[k]=metadata_fields.get(k,0)+1
    for j,im in enumerate(json.loads(images)):
     if im.get('status')!='decoded' or not im.get('phash'):missing+=1;continue
     buffer.append((key,j,im['phash'],im.get('sha256'),im['width'],im['height']));n+=1
    if len(buffer)>=10000:db.executemany('INSERT INTO images VALUES(?,?,?,?,?,?)',buffer);buffer.clear()
   src.close();db.commit()
  counts[dataset]=n;atomic_json(REPORT,dict(state='indexing_all_input_images',images=counts,elapsed_seconds=time.time()-start))
 if buffer:db.executemany('INSERT INTO images VALUES(?,?,?,?,?,?)',buffer)
 db.execute('CREATE INDEX image_phash ON images(phash)');db.commit()
 hashes=[x[0] for x in db.execute('SELECT DISTINCT phash FROM images ORDER BY phash')];values=np.array([int(h,16) for h in hashes],dtype='<u8');values.tofile(O/'hashes.u64')
 db.close();path.replace(O/'image_members.sqlite')
 atomic_json(O/'policy.json',dict(radius=4,blocks=[13,13,13,13,12],exact_search=True,interpretation='conservative_all_input_image_leakage_components_not_confirmed_duplicates',benchmark_quarantine_radius=8,project_metadata_available=False,metadata_fields=metadata_fields,asset_urls_not_project_keys=True))
 src=R/'code/selection_v2/near_groups.cpp';exe=O/'near_groups'
 subprocess.run(['g++','-O3','-std=c++17','-march=native',str(src),'-o',str(exe)],check=True)
 atomic_json(REPORT,dict(state='computing_exact_radius4_components',images=counts,unique_phashes=len(hashes),missing_image_hashes=missing,elapsed_seconds=time.time()-start))
 subprocess.run([str(exe),str(O/'hashes.u64'),str(O/'components.u32')],check=True)
 components=np.fromfile(O/'components.u32',dtype='<u4');assert len(components)==len(values)
 # Benchmark screening includes every input image, not just singleton records.
 refs=json.loads((R/'res/selection_v2/reports/benchmark_index.json').read_text())['records'];nearest=np.full(len(values),65,dtype=np.uint8)
 for b in refs:
  h=b.get('image',{}).get('phash')
  if h:nearest=np.minimum(nearest,np.bitwise_count(values^np.uint64(int(h,16))))
 np.savez_compressed(O/'hash_components.npz',phash=values,component=components,min_benchmark_hamming=nearest)
 atomic_json(REPORT,dict(state='completed_conservative_grouping',images=counts,unique_phashes=len(hashes),components=int(len(np.unique(components))),benchmark_radius8_phashes=int((nearest<=8).sum()),missing_image_hashes=missing,elapsed_seconds=time.time()-start,all_input_images_included=True,project_metadata_available=False,threshold_policy=str(O/'policy.json'),database=str(O/'image_members.sqlite'),code_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),confirmed_contamination_count=None))
 print('joint_near_completed',flush=True)

if __name__=='__main__':main()
