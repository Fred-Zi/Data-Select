"""Joint exact duplicate/benchmark audit; provisional groups, NOT a frozen split.

Source-project recovery and calibrated near-duplicate checks remain explicit
requirements. This stage cannot set global_split_frozen or launch training.
"""
from array import array
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from runtime import atomic_json

ROOT=Path('/storage/zjs')
OUT=ROOT/'data/manifests/global_v2'
REPORT=ROOT/'res/selection_v2/reports/global_exact_audit.json'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    partial=OUT/'exact_groups.sqlite.partial'
    if partial.exists():partial.unlink()
    db=sqlite3.connect(partial)
    db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
    db.execute('CREATE TABLE samples (id INTEGER PRIMARY KEY, record_key TEXT UNIQUE, sample_id TEXT, dataset TEXT, source TEXT, row_index INTEGER, task TEXT, image_count INTEGER, code_hash TEXT, image_hash TEXT, phash TEXT, group_id INTEGER, provisional_split TEXT, status TEXT, source_partition TEXT)')
    db.execute('CREATE TABLE benchmark_hits (id INTEGER, benchmark TEXT, benchmark_id TEXT, kind TEXT)')
    benchmarks=json.loads((ROOT/'res/selection_v2/reports/benchmark_index.json').read_text())['records']
    bench_code={};bench_image={};bench_phash={}
    for b in benchmarks:
        for mapping,value in [(bench_code,b.get('code_sha256')),(bench_image,b.get('image',{}).get('sha256')),
                              (bench_phash,b.get('image',{}).get('phash'))]:
            if value:mapping.setdefault(value,[]).append((b['benchmark'],b['id']))
    parent=array('I');codes={};images={};hits=set();counts=Counter();buffer=[];hit_rows=[]
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            if a>b:a,b=b,a
            parent[b]=a
    def link(mapping,value,i):
        if not value:return
        if value in mapping:union(mapping[value],i)
        else:mapping[value]=i
    started=time.time()
    partitions=json.loads((ROOT/'data/manifests/vinci/source_partitions.json').read_text())['partitions']
    partition_stops=[p['global_stop'] for p in partitions]
    for dataset in ('janus','vinci'):
        markers=sorted((ROOT/'data/manifests'/dataset/'files').glob('*.complete.json'))
        expected=803101 if dataset=='janus' else 1507981
        if sum(json.loads(p.read_text())['rows'] for p in markers)!=expected:
            raise ValueError(dataset+': full source row count not yet restored')
        dataset_offset=0
        for marker in markers:
            spec=json.loads(marker.read_text());source=sqlite3.connect(spec['index'])
            if spec.get('target_hash_contract')!='final_supervised_assistant_only':
                raise ValueError('Text metadata migration is incomplete')
            for row_index,sample_id,task,code_hash,image_count,images_json,status in source.execute(
                'SELECT row_index,sample_id,task,code_hash,image_count,images_json,status FROM records ORDER BY row_index'):
                i=len(parent);parent.append(i);link(codes,code_hash,i)
                infos=json.loads(images_json);sha=infos[0].get('sha256') if len(infos)==1 else None
                phash=infos[0].get('phash') if len(infos)==1 else None
                for im in infos:link(images,im.get('sha256'),i)
                for lookup,key,kind in [(bench_code,code_hash,'code_exact'),(bench_image,sha,'image_exact'),
                                        (bench_phash,phash,'phash_exact_candidate')]:
                    for benchmark,bid in lookup.get(key,[]):
                        hit_rows.append((i,benchmark,bid,kind));hits.add(i)
                key=f'{dataset}:{Path(spec["source"]).stem}:{row_index}'
                partition=(partitions[bisect_right(partition_stops,dataset_offset+row_index)]['file'] if dataset=='vinci'
                           else Path(spec['source']).name.split('-')[0])
                buffer.append((i,key,sample_id,dataset,spec['source'],row_index,task,image_count,code_hash,sha,phash,None,None,status,partition))
                counts[dataset]+=1
                if len(buffer)>=5000:
                    db.executemany('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',buffer);buffer.clear()
                    db.executemany('INSERT INTO benchmark_hits VALUES (?,?,?,?)',hit_rows);hit_rows.clear();db.commit()
            source.close()
            dataset_offset+=spec['rows']
            atomic_json(REPORT,dict(state='indexing',rows=dict(counts),elapsed_seconds=time.time()-started))
            print('indexed',dataset,Path(spec['source']).name,dict(counts),flush=True)
    if buffer:db.executemany('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',buffer)
    if hit_rows:db.executemany('INSERT INTO benchmark_hits VALUES (?,?,?,?)',hit_rows)
    quarantine={find(i) for i in hits};split_counts=Counter();updates=[];group_sizes=Counter();cross_masks={}
    dataset_boundary=counts['janus']
    for i in range(len(parent)):
        root=find(i);group_sizes[root]+=1
        cross_masks[root]=cross_masks.get(root,0)|(1 if i<dataset_boundary else 2)
        if root in quarantine:split='benchmark_quarantine'
        else:
            bucket=int.from_bytes(hashlib.sha256(f'joint-exact-seed42:{root}'.encode()).digest()[:8],'big')%10000
            split='test' if bucket<100 else 'dev' if bucket<200 else 'train'
        split_counts[split]+=1;updates.append((root,split,i))
        if len(updates)>=10000:
            db.executemany('UPDATE samples SET group_id=?,provisional_split=? WHERE id=?',updates);updates.clear()
    if updates:db.executemany('UPDATE samples SET group_id=?,provisional_split=? WHERE id=?',updates)
    db.execute('CREATE INDEX group_lookup ON samples(group_id)')
    db.execute('CREATE INDEX split_lookup ON samples(provisional_split,dataset)')
    db.commit();db.close();partial.replace(OUT/'exact_groups.sqlite')
    atomic_json(REPORT,dict(state='exact_groups_completed_not_frozen',rows=dict(counts),
        groups=len(group_sizes),grouped_extra_rows=len(parent)-len(group_sizes),
        cross_source_groups=sum(mask==3 for mask in cross_masks.values()),largest_group=max(group_sizes.values()),
        benchmark_quarantined_groups=len(quarantine),provisional_split_rows=dict(split_counts),
        database=str(OUT/'exact_groups.sqlite'),elapsed_seconds=time.time()-started,
        training_rows_deleted=False,
        grouping_note='Same image/code groups prevent leakage; different instructions in a group are not automatically deleted',
        pending=['calibrated_nonzero_phash_near_duplicates','project_lineage_when_available','training_eligibility_and_lengths','final_split_freeze'],
        warning='Provisional only; phash exact collisions are quarantined conservatively, not claimed confirmed contamination'))


if __name__=='__main__':main()
