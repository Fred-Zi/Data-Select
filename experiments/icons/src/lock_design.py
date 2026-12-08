"""Publish deterministic comparison IDs and provenance without running another model."""
from collections import Counter
from pathlib import Path
import gzip, hashlib, json, sqlite3, subprocess
import numpy as np
from plan import M,R,hashfile,save
def main():
    cfg=json.loads((M/'plan.json').read_bytes());db=sqlite3.connect(f'file:{M}/design.sqlite?mode=ro&immutable=1',uri=True)
    digest=hashlib.sha256();counts=Counter();order=np.load(M/'features.npy',mmap_mode='r');N=len(order)
    rng=np.random.default_rng(42)
    rand=set(rng.choice(N,cfg['K'],replace=False).tolist())
    with gzip.open(M/'matched_train.tsv.gz','wt') as train,gzip.open(M/'matched_random10.tsv.gz','wt') as randout:
        train.write('id\trecord_key\tpool\ttask\n');randout.write('id\trecord_key\n')
        for n,(i,k,file,task) in enumerate(db.execute("select id,key,file,task from samples where stage='train' order by id")):
            assert i==order[n]
            pool=file.partition('_')[0];counts[pool]+=1;digest.update(k)
            train.write(f'{i}\t{k.hex()}\t{pool}\t{task}\n')
            if n in rand:randout.write(f'{i}\t{k.hex()}\n')
    assert sum(counts.values())==N
    source={'ICONS':subprocess.check_output(['git','-C',str(R/'official'),'rev-parse','HEAD'],text=True).strip(),
            'base_files':json.loads((R/'configs/base_lock.json').read_bytes()),
            'public_sources':json.loads((M/'pool.json').read_bytes())['sources'],
            'source_coordinates_sha256':hashfile(M/'pool.json'),'frozen_design_sha256':hashfile(M/'design.sqlite'),
            'candidate_key_digest':digest.hexdigest(),'candidate_counts':dict(counts),'N':N,'K':cfg['K'],'benchmark_screen':cfg['benchmark_counts'],
            'reference_sha256':hashfile(M/'references.json'),'dev_sha256':hashfile(M/'independent_dev.json'),
            'source_code':{p.name:hashfile(p) for p in sorted((R/'src').glob('*.py'))}}
    save(R/'source_lock.json',source)
if __name__=='__main__':main()
