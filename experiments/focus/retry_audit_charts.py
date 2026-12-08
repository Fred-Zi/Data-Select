"""Rerun the same chart IDs after exact-export-crop correction."""
import json
from pathlib import Path
import shutil
import subprocess
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text());retry=[]
    for sample in manifest['examples']:
        if sample['task']!='python_chart' or not sample.get('input'):continue
        path=Path(sample['output'])/'render_status.json'
        backup=path.with_name('render_status.before_exact_crop.json')
        if not backup.exists():shutil.copy2(path,backup)
        path.unlink();retry.append(sample)
    path=ROOT/'manifest.exact_crop_retry.json';atomic_json(path,dict(manifest,examples=retry))
    print('retry_records',len(retry),flush=True)
    subprocess.run(['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',
        '/storage/zjs/code/selection_v2/render_examples.py','--manifest',str(path)],check=True)


if __name__=='__main__':main()
