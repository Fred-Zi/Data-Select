"""Locate frozen samples and verify on-demand images against the ingestion hashes."""
import contextlib
import hashlib
import itertools
import json
import pathlib
import shutil
import sqlite3
import tempfile
import zlib

import numpy as np

from recover_timeouts import chunked_open

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'configs/fullscale/prism.json').read_text())
FROZEN = ROOT/CFG['freeze_dir']
LOCK = json.loads((ROOT/'source_lock.json').read_text())
INPUTS = json.loads((FROZEN/'input_lock.json').read_text())['inputs']
REPORT = json.loads((FROZEN/'frozen.json').read_text())
INDEX = np.load(FROZEN/'sample_index.npy', mmap_mode='r')
SCRATCH = pathlib.Path(CFG['scratch_parent'])/(ROOT.name+'-prism-v3')
LOG = ROOT/'logs/fullscale/prism'
SCORES = ROOT/'scores/fullscale/prism'
SELECTED = ROOT/'selected_ids/fullscale/prism'
SOURCES = ('JanusCode', 'VinciCoder')
OFFSETS = np.cumsum([0] + [x['N'] for x in INPUTS])


def guard(path, extra=0):
    reserve = CFG['persistent_reserve_bytes'] if path.stat().st_dev == ROOT.stat().st_dev else CFG['scratch_reserve_bytes']
    if shutil.disk_usage(path).free < reserve + extra:
        raise RuntimeError(f'Capacity guard: {path}; required {reserve + extra} free bytes')


def dump(path, value):
    guard(ROOT, 2**20)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_frozen():
    assert sha_file(FROZEN/'sample_index.npy') == REPORT['sample_index_sha256']
    assert sha_file(ROOT/'source_lock.json') == REPORT['source_lock_sha256']
    assert not any(REPORT['group_overlap'].values())


def shard_ids(shard, *, images_only=False):
    start, stop = OFFSETS[shard:shard+2]
    a = INDEX[start:stop]
    ok = a['eligible'] & (a['split']==0)
    if images_only:
        ok &= a['image_count']>0
    return np.flatnonzero(ok)+start


def features_dir(shard):
    return (ROOT/CFG['janus_features'] if INPUTS[shard]['source']=='JanusCode'
            else SCRATCH/'features')


def feature_paths(shard):
    directory = features_dir(shard)
    return directory/f'{shard:02}.float32', directory/f'{shard:02}.json'


def key(i):
    return bytes(INDEX['key'][i]).hex()


def v2_image_path(digest):
    cfg = json.loads((ROOT/'configs/v2/run.json').read_text())
    return pathlib.Path(cfg['image_cache'])/digest


def records_for(shard, ids, *, force_remote=False):
    """Yield records with local image paths valid until the iterator advances."""
    import pyarrow.parquet as pq
    inp = INPUTS[shard]
    assert np.all(INDEX['shard'][ids] == shard) and np.all(ids[1:] > ids[:-1])
    spec = LOCK[inp['source']]
    obj = next(o for o in spec['parquet_object_lock']['parquet_objects'] if o['path']==inp['shard'])
    url = f"https://hf-mirror.com/datasets/{spec['repo']}/resolve/{spec['revision']}/{inp['shard']}"
    with contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(sqlite3.connect(f"file:{ROOT/inp['path']}?mode=ro",uri=True)))
        pf = table = None
        group_offsets = None
        previous = None
        column = 'images' if inp['source']=='JanusCode' else 'image'
        for i in ids:
            entry = INDEX[i]; row = int(entry['row'])
            packed = db.execute('SELECT record_key,payload FROM records WHERE source_row=?',(row,)).fetchone()
            r = json.loads(zlib.decompress(packed[1])); assert packed[0].hex()==r['record_key']==key(i)
            assert r['eligibility']['eligible'] and r['source_row']==row and r['source_shard']==inp['shard']
            expected = r['image_hashes']; assert len(expected)==entry['image_count'] and all(expected)
            if not expected:
                yield i,r,False
                continue
            paths = [v2_image_path(h) for h in expected]
            if not force_remote and all(p.is_file() and sha_file(p)==h for p,h in zip(paths,expected)):
                r['images']=[str(p) for p in paths];yield i,r,False
                continue
            if pf is None:
                f = stack.enter_context(chunked_open(url,client_kwargs={'trust_env':True}))
                assert f.size==obj['size']
                pf=pq.ParquetFile(f);assert pf.metadata.num_rows==inp['N']
                group_offsets=list(itertools.accumulate([0]+[pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)]))
            g=r['row_group']; assert group_offsets[g]<=row<group_offsets[g+1]
            if g!=previous:
                table=None
                table=pf.read_row_group(g,columns=[column],use_threads=False)
                previous=g
            raw=table[column][row-group_offsets[g]].as_py()
            images = [im['bytes'] for im in raw] if column=='images' else [raw]
            assert len(images)==len(expected) and [hashlib.sha256(x).hexdigest() for x in images]==expected, key(i)
            guard(SCRATCH,sum(map(len,images)))
            with tempfile.TemporaryDirectory(prefix='native-',dir=SCRATCH) as tmp:
                paths=[]
                for j,b in enumerate(images):
                    p=pathlib.Path(tmp)/str(j);p.write_bytes(b);paths.append(str(p))
                r['images']=paths
                yield i,r,True


def image_capacity_bytes(shards):
    return sum(len(shard_ids(s,images_only=True))*CFG['feature_dim']*4 for s in shards)
