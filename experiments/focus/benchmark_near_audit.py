"""Exact Hamming distances to benchmark pHashes; candidates, not contamination labels.

Screening radii 0/2/4/8 are reported together. No radius is selected using test
performance, no sample is deleted here, and no final split gate is changed.
"""
import json
from pathlib import Path
import sqlite3
import time
import numpy as np
from runtime import atomic_json

ROOT=Path('/storage/zjs');OUT=ROOT/'data/manifests/global_v2'
REPORT=ROOT/'res/selection_v2/reports/benchmark_near_audit.json'


def main():
    started=time.time();db=sqlite3.connect(OUT/'exact_groups.sqlite')
    strings=[row[0] for row in db.execute('SELECT DISTINCT phash FROM samples WHERE phash IS NOT NULL ORDER BY phash')]
    values=np.fromiter((int(s,16) for s in strings),dtype=np.uint64,count=len(strings))
    raw=json.loads((ROOT/'res/selection_v2/reports/benchmark_index.json').read_text())['records']
    unique={}
    for b in raw:
        value=b.get('image',{}).get('phash')
        if value:unique.setdefault(value,dict(benchmark=b['benchmark'],id=b['id']))
    references=sorted(unique.items());minimum=np.full(values.shape,65,dtype=np.uint8)
    nearest=np.full(values.shape,65535,dtype=np.uint16)
    for index,(string,label) in enumerate(references):
        distance=np.bitwise_count(values ^ np.uint64(int(string,16)))
        better=distance<minimum;minimum[better]=distance[better];nearest[better]=index
        if index%100==0:
            atomic_json(REPORT,dict(state='computing_exact_hamming',benchmarks_done=index,total_benchmark_signatures=len(references),unique_source_signatures=len(values)))
    assert int((minimum==0).sum())==len(set(strings)&set(unique))
    np.savez_compressed(OUT/'benchmark_phash_distances.npz',phash=values,min_hamming=minimum,nearest_reference=nearest)
    atomic_json(OUT/'benchmark_phash_reference_ids.json',[dict(phash=h,**label) for h,label in references])
    target=OUT/'benchmark_near.sqlite';temporary=target.with_suffix('.sqlite.partial')
    if temporary.exists():temporary.unlink()
    candidates=sqlite3.connect(temporary)
    candidates.execute('CREATE TABLE candidates (phash TEXT PRIMARY KEY,min_hamming INTEGER,benchmark TEXT,benchmark_id TEXT)')
    selected=np.flatnonzero(minimum<=8)
    batch=[]
    for i in selected:
        label=references[int(nearest[i])][1]
        batch.append((strings[i],int(minimum[i]),label['benchmark'],label['id']))
        if len(batch)>=10000:
            candidates.executemany('INSERT INTO candidates VALUES (?,?,?,?)',batch);batch.clear()
    if batch:candidates.executemany('INSERT INTO candidates VALUES (?,?,?,?)',batch)
    candidates.commit();candidates.close();temporary.replace(target);db.close()
    atomic_json(REPORT,dict(state='screening_completed_pending_validation',unique_source_signatures=len(values),
        benchmark_signatures=len(references),candidates_by_radius={str(r):int((minimum<=r).sum()) for r in (0,2,4,8)},
        elapsed_seconds=time.time()-started,database=str(target),
        interpretation='pHash proximity is an audit candidate, not confirmed duplicated content',
        pending=['development_only_threshold_calibration','candidate_image_or_project_verification','apply_confirmed_global_group_exclusions','freeze_final_split']))
    print('benchmark_near_screening_completed',len(selected),flush=True)


if __name__=='__main__':main()
