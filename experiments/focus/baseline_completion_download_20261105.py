"""CPU-only public model downloads and isolated OpenCLIP dependency install."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from huggingface_hub import snapshot_download
from runtime import atomic_json

OUT = Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
MODELS = {
    'clip': ('laion/CLIP-ViT-bigG-14-laion2B-39B-b160k',
             '743c27bd53dfe508a0ade0f50698f99b39d03bec',
             ['open_clip_model.safetensors', 'open_clip_config.json', '*.txt', '*token*.json', 'vocab.json']),
    'reward': ('OpenAssistant/reward-model-deberta-v3-large-v2',
               'c355404efa9ad2ad069f3a197cae0523c14244fc',
               ['pytorch_model.bin', 'config.json', '*token*.json', 'spm.model', 'added_tokens.json']),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'), 'This job is CPU only'
    assert shutil.disk_usage(OUT).free > 40*2**30, '20GiB reserve plus bounded downloads'
    vendor = OUT/'vendor'
    vendor.mkdir(exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(vendor),
                    'open_clip_torch==3.2.0', 'ftfy==6.3.1'], check=True)
    if importlib.util.find_spec('timm') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(vendor), 'timm==1.0.22'], check=True)
    def fetch(item):
        name, (repo, revision, files) = item
        path = snapshot_download(repo, revision=revision, allow_patterns=files, max_workers=2)
        result = dict(repo=repo, revision=revision, path=path)
        atomic_json(OUT/(name+'_download.json'), result)
        return name, result
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(fetch, MODELS.items()))
    atomic_json(OUT/'download.json', dict(state='completed', models=results, vendor=str(vendor),
        disk_free_gib=shutil.disk_usage(OUT).free/2**30))


if __name__ == '__main__':
    main()
