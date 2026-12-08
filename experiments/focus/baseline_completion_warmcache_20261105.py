"""Sequentially warm only the task's existing model weights; no extra copies."""
import json
import os
from pathlib import Path
import time


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for path in sorted(Path('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct').glob('*.safetensors')):
        tick=time.time();total=0
        with path.open('rb',buffering=0) as source:
            os.posix_fadvise(source.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
            while chunk:=source.read(16*2**20):total+=len(chunk)
        print(json.dumps(dict(file=path.name,bytes_read=total,seconds=time.time()-tick)),flush=True)


if __name__=='__main__':main()
