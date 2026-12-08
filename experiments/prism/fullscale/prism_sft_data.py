"""Materialize exact PRISM selections and independent dev images for offline SFT."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import zlib

import numpy as np

import prism_data as data
from selection_contract import CONFIG, POLICY, PRISM_SELECTED, PRISM_VARIANT, top_indices

RUN = json.loads((data.ROOT/'configs/fullscale/run.json').read_text())
TRAIN = RUN['training']


def catalog(source, pilot=False):
    source_id=data.SOURCES.index(source)
    test=data.INDEX['eligible']&(data.INDEX['source']==source_id)
    dev_keys=json.loads((data.FROZEN/f'{source}_dev.json').read_text())['ids']
    wanted={bytes.fromhex(k) for k in dev_keys}
    dev=np.array([i for i in np.flatnonzero(test&(data.INDEX['split']==1)) if bytes(data.INDEX['key'][i]) in wanted],dtype=np.int64)
    assert len(dev)==len(wanted)
    if pilot:
        short=(data.INDEX['tokens']<=2048)&(data.INDEX['image_count']==0)
        train=np.flatnonzero(test&(data.INDEX['split']==0)&short)[:16];dev=dev[short[dev]][:2]
        assert len(train)==16 and len(dev)==2
        lock='pilot_real_frozen_rows_unranked'
    else:
        file=PRISM_SELECTED/f'{source}.json';selection=json.loads(file.read_text());lock=data.sha_file(file)
        assert selection['variant']==PRISM_VARIANT and selection['source']==source
        assert selection['frozen_index_sha256']==data.REPORT['sample_index_sha256']
        assert selection['selection_policy']==CONFIG['policy'] and selection['selection_policy_sha256']==data.sha_file(POLICY)
        assert selection['fallback_K']==0
        scores=data.ROOT/selection['score_file'];assert data.sha_file(scores)==selection['score_sha256']
        score_rows=np.load(scores,mmap_mode='r')
        ids=np.flatnonzero(test&(data.INDEX['split']==0))
        assert np.array_equal(score_rows['index'],ids) and np.array_equal(score_rows['key'],data.INDEX['key'][ids])
        top=top_indices(source,'prism',score_rows)
        assert np.array_equal(np.sort(top),np.flatnonzero(score_rows['selected']))
        train=score_rows['index'][top].astype(np.int64)
        assert len(train)==selection['K']==data.REPORT['sources'][source]['selected_budget_K']
        assert [data.key(i) for i in train]==selection['selected_ids'] and len(set(train))==len(train)
    assert np.all(test[train] & (data.INDEX['split'][train]==0))
    assert not np.intersect1d(data.INDEX['component'][train],data.INDEX['component'][dev]).size
    return train,dev,lock


def cache_for(source,pilot=False):
    return data.SCRATCH/'sft'/('pilot' if pilot else source)


def ready_path(source,pilot=False):
    return cache_for(source,pilot)/('ready.json' if pilot else 'ready-top10.json')


def stage(source,pilot=False):
    train,dev,lock=catalog(source,pilot);indices=np.sort(np.concatenate([train,dev]))
    cache=cache_for(source,pilot);images=cache/'images';images.mkdir(parents=True,exist_ok=True)
    done=0
    for shard in np.unique(data.INDEX['shard'][indices]):
        matched=indices[(data.INDEX['shard'][indices]==shard)&(data.INDEX['image_count'][indices]>0)]
        if not len(matched):continue
        # Only read remote pixels where the isolated cache is missing.
        with sqlite3.connect(f"file:{data.ROOT/data.INPUTS[shard]['path']}?mode=ro",uri=True) as db:
            remaining=[]
            for i in matched:
                payload=db.execute('SELECT payload FROM records WHERE source_row=?',(int(data.INDEX['row'][i]),)).fetchone()[0]
                hashes=json.loads(zlib.decompress(payload))['image_hashes']
                assert all(hashes)
                if not all((images/h).is_file() and data.sha_file(images/h)==h for h in hashes):remaining.append(i)
        for i,r,_ in data.records_for(shard,np.array(remaining,dtype=np.int64)):
            for src,digest in zip(r['images'],r['image_hashes']):
                dst=images/digest
                if dst.exists() and data.sha_file(dst)==digest:continue
                data.guard(cache,os.stat(src).st_size+2**20)
                tmp=dst.with_suffix('.tmp');shutil.copyfile(src,tmp);assert data.sha_file(tmp)==digest;tmp.replace(dst)
            done+=1
            if done%256==0:print('STAGE_IMAGES',source,done,flush=True)
        print('STAGE_SHARD_READY',source,shard,len(matched),flush=True)
    ready={'source':source,'train':len(train),'dev':len(dev),'pilot':pilot,'selection_sha256':lock,
           'index_sha256':data.REPORT['sample_index_sha256'],'images_cache':str(images)}
    data.dump(ready_path(source,pilot),ready);print('SFT_DATA_READY',json.dumps(ready),flush=True)


class Records:
    def __init__(self,cache):
        self.cache=cache/'images';self.connections={}

    def get(self,i):
        entry=data.INDEX[i];s=int(entry['shard'])
        if s not in self.connections:
            self.connections[s]=sqlite3.connect(f"file:{data.ROOT/data.INPUTS[s]['path']}?mode=ro",uri=True)
        k,p=self.connections[s].execute('SELECT record_key,payload FROM records WHERE source_row=?',(int(entry['row']),)).fetchone()
        r=json.loads(zlib.decompress(p));assert k.hex()==r['record_key']==data.key(i)
        r['images']=[str(self.cache/h) for h in r['image_hashes']]
        assert all(data.sha_file(self.cache/h)==h for h in r['image_hashes'])
        return r


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    ap=argparse.ArgumentParser();ap.add_argument('source',choices=data.SOURCES);ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    data.verify_frozen();stage(args.source,args.pilot)
