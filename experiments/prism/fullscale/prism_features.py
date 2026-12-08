"""PRISM v5 decoder-0 features for all eligible image records in the frozen pool."""
import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

import prism_data as data

sys.path.insert(0, str(data.ROOT/'v2'))
from runtime import base_model, encode, processor


class FirstDecoderDone(Exception):
    pass


class Extractor:
    def __init__(self):
        self.proc = processor()
        self.model = base_model().eval()
        self.layer = self.model.model.language_model.layers[0]

    @torch.inference_mode()
    def vector(self, record, *, stop_after_layer=True):
        batch, meta = encode(self.proc, record, data.CFG['max_length'])
        assert meta == record['eligibility']['meta'], record['record_key']
        del batch['labels']
        visual = (batch['input_ids'][0]==151655).nonzero().flatten().cuda()
        assert len(visual) == meta['image_tokens'] > 0
        out = None

        def hook(_module, _inputs, outputs):
            nonlocal out
            hidden = outputs[0] if isinstance(outputs,tuple) else outputs
            # Pool immediately, before DeepStack mutates decoder-0 output.
            out = hidden[0,visual].float().mean(0).cpu().numpy()
            if stop_after_layer:
                raise FirstDecoderDone

        handle = self.layer.register_forward_hook(hook)
        try:
            self.model.model(**{k:v.cuda() for k,v in batch.items()},use_cache=False)
        except FirstDecoderDone:
            if not stop_after_layer:raise
        finally:
            handle.remove()
        assert out.shape==(data.CFG['feature_dim'],) and np.isfinite(out).all()
        return out


def fingerprint():
    files=['configs/fullscale/prism.json','source_lock.json','environment.lock','fullscale/prism_features.py',
           'fullscale/prism_data.py','fullscale/recover_timeouts.py','v2/runtime.py','scripts/common.py','configs/run.json']
    return {p:data.sha_file(data.ROOT/p) for p in files}


def validate(extractor):
    proof=[]
    for shard in [0,28]:
        ids=data.shard_ids(shard,images_only=True)[:2]
        for i,r,remote in data.records_for(shard,ids,force_remote=True):
            short=extractor.vector(r)
            full=extractor.vector(r,stop_after_layer=False)
            assert remote and np.array_equal(short,full),r['record_key']
            proof.append({'source':r['source'],'record_key':r['record_key'],'tokens':r['eligibility']['meta']['tokens'],
                          'image_hashes':r['image_hashes'],'equal_full_forward':True,
                          'vector_sha256':hashlib.sha256(short.tobytes()).hexdigest()})
    data.dump(data.LOG/'feature_validation.json',{'examples':proof,'fingerprint':fingerprint(),
              'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'peak_allocated':torch.cuda.max_memory_allocated()})
    print('FEATURE_VALIDATION_PASS',len(proof),flush=True)


def extract(extractor,shard,ids):
    vec,state=data.feature_paths(shard);vec.parent.mkdir(parents=True,exist_ok=True)
    step=data.CFG['feature_dim']*4
    identity={'files':fingerprint(),'ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
              'sample_index_sha256':data.REPORT['sample_index_sha256'],'samples':len(ids),'stride':step}
    if state.exists():assert json.loads(state.read_text())==identity,'unsafe feature resume: identity mismatch'
    else:
        assert not vec.exists(),'features exist without identity';data.dump(state,identity)
    start=time.monotonic()
    with vec.open('a+b',buffering=0) as f:
        size=vec.stat().st_size
        done,tail=divmod(size,step)
        if tail:f.truncate(done*step)
        assert done<=len(ids)
        print('SHARD_BEGIN',shard,data.INPUTS[shard]['shard'],done,len(ids),flush=True)
        torch.cuda.reset_peak_memory_stats()
        for j,(i,r,remote) in enumerate(data.records_for(shard,ids[done:]),done+1):
            v=extractor.vector(r)
            data.guard(vec.parent,step+2**20)
            if f.write(v.astype('<f4',copy=False).tobytes())!=step:raise IOError('short feature write')
            os.fdatasync(f.fileno())
            if j==done+1 or j%128==0 or j==len(ids):
                result={'shard':shard,'source':r['source'],'processed':j,'total':len(ids),'last_record_key':data.key(i),
                        'remote':remote,'new_samples':j-done,'seconds':time.monotonic()-start,
                        'peak_allocated':torch.cuda.max_memory_allocated(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],
                        'ephemeral':vec.parent.is_relative_to(data.SCRATCH)}
                data.dump(data.LOG/f'shard_{shard:02}.json',result);print(json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validate',action='store_true');args=ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==1
    torch.set_num_threads(4);torch.manual_seed(data.CFG['seed'])
    data.verify_frozen();data.SCRATCH.mkdir(parents=True,exist_ok=True)
    if args.validate:validate(Extractor());return
    extractor=None
    shards=[]
    for s in range(len(data.INPUTS)):
        ids=data.shard_ids(s,images_only=True)
        if len(ids):shards.append((s,ids))
    # Run Janus first, and start each source with its largest shard for load balance.
    for shard,ids in sorted(shards,key=lambda x:(data.INPUTS[x[0]]['source'],-len(x[1]),x[0])):
        vec,state=data.feature_paths(shard)
        if vec.exists() and vec.stat().st_size==len(ids)*data.CFG['feature_dim']*4:continue
        with (data.LOG/f'shard_{shard:02}.lock').open('a') as lease:
            try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if extractor is None:extractor=Extractor()
            extract(extractor,shard,ids)


if __name__=='__main__':main()
