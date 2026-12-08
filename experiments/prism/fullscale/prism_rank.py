"""Exact PRISM v5 full-pool ranking. Never allocate an N by N matrix."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''

import argparse
import hashlib
import json

import numpy as np

import prism_data as data
from selection_contract import CONFIG, POLICY, PRISM_SCORES, PRISM_SELECTED, PRISM_VARIANT, top_indices


def blocks(matrices, block=512):
    for m in matrices:
        for start in range(0,len(m),block):
            yield np.array(m[start:start+block],dtype=np.float64,copy=True)


def scores(matrices):
    n=sum(len(m) for m in matrices)
    assert n>1
    mu=sum(x.sum(axis=0) for x in blocks(matrices))/n

    def normalized():
        for z in blocks(matrices):
            z-=mu
            z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
            yield z

    zsum=sum(z.sum(axis=0) for z in normalized())
    return np.concatenate([(z@zsum-np.einsum('ij,ij->i',z,z))/(n-1) for z in normalized()])


def save_array(path,array):
    data.guard(data.ROOT,array.nbytes+2**20);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,array);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def score_table(source):
    shards=[i for i,x in enumerate(data.INPUTS) if x['source']==source]
    ids=np.concatenate([data.shard_ids(s) for s in shards])
    record=np.empty(len(ids),dtype=[('index','<u4'),('key','V32'),('score','<f8'),('score_available','?'),('selected','?')]);record['index']=ids
    record['key']=data.INDEX['key'][ids];record['score']=np.nan;record['selected']=False
    record['score_available']=data.INDEX['image_count'][ids]>0
    matrices=[];feature_hashes={};fingerprint=None
    for s in shards:
        n=len(data.shard_ids(s,images_only=True))
        if not n:continue
        feature,metadata=data.feature_paths(s)
        info=json.loads(metadata.read_text());assert info['samples']==n
        assert info['ids_sha256']==hashlib.sha256(data.shard_ids(s,images_only=True).tobytes()).hexdigest()
        assert info['sample_index_sha256']==data.REPORT['sample_index_sha256']
        if fingerprint is None:fingerprint=info['files']
        assert fingerprint==info['files'];assert feature.stat().st_size==n*4*data.CFG['feature_dim']
        feature_hashes[str(s)]=data.sha_file(feature)
        matrices.append(np.memmap(feature,mode='r',dtype='<f4',shape=(n,data.CFG['feature_dim'])))
    record['score'][record['score_available']]=scores(matrices)
    sample=np.concatenate([m[:2] for m in matrices]).astype(np.float64)
    z=sample-sample.mean(0);z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    pair=z@z.T;ref=(pair.sum(1)-pair.diagonal())/(len(z)-1)
    small=scores([sample]);error=float(np.max(np.abs(ref-small)));assert error<1e-12
    assert np.array_equal(np.argsort(ref,kind='stable'),np.argsort(small,kind='stable'))
    return record, {'feature_hashes':feature_hashes,'feature_fingerprint':fingerprint,
                    'pairwise_validation':{'N':len(sample),'max_abs_error':error,'rank_equal':True}}


def reuse_scores(source):
    old_selection=data.SELECTED/f'{source}.json'
    previous=json.loads(old_selection.read_text())
    assert previous['variant']==data.CFG['variant'] and previous['source']==source
    assert previous['frozen_index_sha256']==data.REPORT['sample_index_sha256']
    path=data.ROOT/previous['score_file']
    assert data.sha_file(path)==previous['score_sha256']
    old=np.load(path,mmap_mode='r')
    ids=np.concatenate([data.shard_ids(s) for s,x in enumerate(data.INPUTS) if x['source']==source])
    assert np.array_equal(old['index'],ids) and np.array_equal(old['key'],data.INDEX['key'][ids])
    assert np.array_equal(old['score_available'],np.isfinite(old['score']))
    record=old[['index','key','score','score_available','selected']].copy()
    provenance={k:previous[k] for k in ['feature_hashes','feature_fingerprint','pairwise_validation']}
    provenance['reused_score_sha256']=previous['score_sha256']
    return record,provenance


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',choices=data.SOURCES);ap.add_argument('--reuse-existing-scores',action='store_true');args=ap.parse_args()
    data.verify_frozen();source=args.source
    selection=PRISM_SELECTED/f'{source}.json'
    if selection.exists():print('ALREADY_RANKED',source,flush=True);return
    record,provenance=(reuse_scores(source) if args.reuse_existing_scores else score_table(source))
    top=top_indices(source,'prism',record)
    record['selected']=False;record['selected'][top]=True
    out=PRISM_SCORES/f'{source}.npy';save_array(out,record)
    support=int(record['score_available'].sum())
    data.dump(selection,{'variant':PRISM_VARIANT,'source':source,'N':len(record),'K':len(top),
              'supports':support,'fallback_K':0,'selected_ids':[bytes(x).hex() for x in record['key'][top]],
              'frozen_index_sha256':data.REPORT['sample_index_sha256'],**provenance,
              'score_file':str(out.relative_to(data.ROOT)),'score_sha256':data.sha_file(out),
              'selection_policy':CONFIG['policy'],'selection_policy_sha256':data.sha_file(POLICY),
              'score_direction':'ascending redundancy with record_key ties','common_controlled_comparison':False})
    print('RANK_COMPLETE',source,len(record),len(top),support,0,flush=True)


if __name__=='__main__':main()
