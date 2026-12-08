"""CPU-only content identity for local base weights, without another copy."""
import hashlib
from pathlib import Path
import time
from runtime import atomic_json


def main():
    root=Path('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct')
    results=[]
    for path in sorted(root.glob('*.safetensors')):
        start=time.time();digest=hashlib.sha256()
        stat=path.stat()
        with path.open('rb') as source:
            while chunk:=source.read(4*1024*1024):digest.update(chunk)
        if path.stat().st_mtime_ns!=stat.st_mtime_ns or path.stat().st_size!=stat.st_size:
            raise RuntimeError('Weights changed while fingerprinting: '+str(path))
        result=dict(path=str(path),bytes=stat.st_size,sha256=digest.hexdigest(),elapsed_seconds=time.time()-start)
        results.append(result);print(result,flush=True)
        atomic_json('/storage/zjs/res/selection_v2/reports/model_weights.json',dict(state='fingerprinting',files=results))
    if len(results)!=4:raise ValueError('Expected four Qwen3-VL-8B weight shards')
    atomic_json('/storage/zjs/res/selection_v2/reports/model_weights.json',dict(state='fingerprinted',files=results))


if __name__=='__main__':main()
