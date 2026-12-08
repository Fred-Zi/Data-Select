"""Rerender only documents with duplicate source IDs after mask isolation fix."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text());retry=[]
    for sample in manifest['examples']:
        directory=Path(sample['output']);elements=directory/'elements.json'
        if not elements.exists():continue
        counts=Counter(n.get('original_id') for n in json.loads(elements.read_text()) if n.get('original_id'))
        if not any(n>1 for n in counts.values()):continue
        path=directory/'render_status.json';backup=directory/'render_status.before_duplicate_fix.json'
        if not backup.exists():shutil.copy2(path,backup)
        path.unlink();retry.append(sample)
    path=ROOT/'manifest.duplicate_retry.json';atomic_json(path,dict(manifest,examples=retry))
    print('retry_records',len(retry),flush=True)
    subprocess.run(['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',
        '/storage/zjs/code/selection_v2/render_examples.py','--manifest',str(path)],check=True)


if __name__=='__main__':main()
