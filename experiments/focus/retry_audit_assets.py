"""Retry only references affected by the declared-asset and raster fixes."""
import json
from pathlib import Path
import shutil
import subprocess
from source_mapping import reference_candidates
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text());retry=[]
    for sample in manifest['examples']:
        path=Path(sample['output'])/'render_status.json';status=json.loads(path.read_text())
        if status.get('alignment_verified') or not sample.get('input'):continue
        declared=any('placehold.co/' in c['code'] for c in reference_candidates(sample))
        if declared or status['state']=='render_failed':
            backup=path.with_name('render_status.before_assets.json')
            if not backup.exists():shutil.copy2(path,backup)
            path.unlink();retry.append(sample)
    path=ROOT/'manifest.assets_retry.json';atomic_json(path,dict(manifest,examples=retry))
    print('retry_records',len(retry),flush=True)
    subprocess.run(['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',
        '/storage/zjs/code/selection_v2/render_examples.py','--manifest',str(path)],check=True)


if __name__=='__main__':main()
