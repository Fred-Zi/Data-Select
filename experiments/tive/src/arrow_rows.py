"""Read original Vinci Arrow rows without unpacking the full source onto the GPU host."""
import bisect,hashlib,json
from functools import lru_cache
from pathlib import Path
import pyarrow as pa
from catalog import DATA,encode
@lru_cache(maxsize=24)
def batches(filename):
    f=DATA/'VinciCoder-1.6M-SFT/train'/filename
    override=json.loads((DATA/'manifests/vinci/source_overrides.json').read_bytes())
    if filename in override:f=Path(override[filename]['replacement'])
    mmap=pa.memory_map(str(f));arr=list(pa.ipc.open_stream(mmap));ends=[];n=0
    for b in arr:n+=len(b);ends.append(n)
    return mmap,arr,ends
def read_row(filename,pos,meta):
    _,arr,ends=batches(filename);j=bisect.bisect_right(ends,pos);x=arr[j].slice(pos-(ends[j-1] if j else 0),1).to_pylist()[0]
    blob=x['image'];assert hashlib.sha256(blob).hexdigest()==meta.pop('img_sha'),(filename,pos)
    meta['messages']=[{'role':'user','content':x['user_content']},{'role':'assistant','content':x['assistant_content']}]
    expected=meta.pop('dev_msgs_sha',None)
    if expected:assert hashlib.sha256(encode(meta['messages'])).hexdigest()==expected
    return meta,blob
