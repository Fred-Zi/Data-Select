"""Small deterministic paired image review; candidates are never auto-confirmed."""
from pathlib import Path
from collections import defaultdict
import json,sqlite3,hashlib,base64
from PIL import Image,ImageOps,ImageDraw
from adapter import decode_image
from runtime import atomic_json
R=Path('/storage/zjs');O=R/'res/selection_v2/near_review_16'

def get_image(src,dataset,index):
 import pyarrow as pa
 if dataset=='vinci':
  with pa.memory_map(src,'r') as f:
   offset=0
   for batch in pa.ipc.open_stream(f):
    if offset+len(batch)>index:return batch.column(batch.schema.get_field_index('image'))[index-offset].as_py()
    offset+=len(batch)
 else:
  import pyarrow.parquet as pq
  f=pq.ParquetFile(src);offset=0
  for group in range(f.num_row_groups):
   n=f.metadata.row_group(group).num_rows
   if offset+n>index:return f.read_row_group(group,columns=['images']).slice(index-offset,1).to_pylist()[0]['images'][0]
   offset+=n
 raise IndexError(index)

def main():
 O.mkdir(exist_ok=True);d=sqlite3.connect('file:/storage/zjs/data/manifests/global_v2/exact_groups.sqlite?mode=ro',uri=True)
 d.execute('ATTACH DATABASE ? AS near',('/storage/zjs/data/manifests/global_v2/benchmark_near.sqlite',));picks=defaultdict(list)
 for dataset,task,dist,key,src,ri,bench,bid,sha in d.execute('SELECT s.dataset,s.task,n.min_hamming,s.record_key,s.source,s.row_index,n.benchmark,n.benchmark_id,s.image_hash FROM samples s JOIN near.candidates n USING(phash)'):
  bucket='0' if dist==0 else '1-2' if dist<=2 else '3-4' if dist<=4 else '5-8'
  row=dict(dataset=dataset,task=task,distance=dist,record_key=key,source=src,row_index=ri,benchmark=bench,benchmark_id=bid,sha256=sha)
  picks[(dataset,bucket)].append((hashlib.sha256(('near-review42:'+key).encode()).hexdigest(),row))
 refs={(x['benchmark'],x['id']):x for x in json.loads((R/'res/selection_v2/reports/benchmark_index.json').read_text())['records']};rows=[]
 for stratum,choices in sorted(picks.items()):
  for _,x in sorted(choices)[:2]:
   raw=get_image(x['source'],x['dataset'],x['row_index']);rawbytes=raw.get('bytes') if isinstance(raw,dict) else base64.b64decode(raw.split(',')[-1],validate=True) if isinstance(raw,str) else raw
   assert hashlib.sha256(rawbytes).hexdigest()==x['sha256']
   im=decode_image(raw);b=refs[x['benchmark'],x['benchmark_id']];ref=Image.open(b['image_path']).convert('RGB');directory=O/f'{len(rows):02d}';directory.mkdir(exist_ok=True)
   im.save(directory/'source.png');ref.save(directory/'benchmark.png')
   canvas=Image.new('RGB',(1000,560),'#ddd');draw=ImageDraw.Draw(canvas)
   for j,(pic,title) in enumerate([(im,x['dataset']+'/'+x['task']),(ref,x['benchmark']+'/'+x['benchmark_id'])]):
    thumb=ImageOps.contain(pic,(490,515));canvas.paste(thumb,(j*500+(490-thumb.width)//2,40));draw.text((j*500+5,5),title,fill='black')
   canvas.save(directory/'pair.jpg',quality=92);x.update(pair_index=len(rows),bucket=stratum[1],pair_image=str(directory/'pair.jpg'),visual_verdict=None);rows.append(x)
 atomic_json(O/'manifest.json',dict(state='paired_candidates_prepared_pending_visual_adjudication',examples=rows,all_are_already_conservatively_quarantined=True,no_test_model_results_used=True))
 print('paired_candidates',len(rows),flush=True)
if __name__=='__main__':main()
