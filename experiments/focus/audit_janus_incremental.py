"""Audit completed Janus files while the remaining snapshot downloads on CPU."""
import json
from pathlib import Path
import time
from audit import audit_file
from runtime import atomic_json

ROOT=Path('/storage/zjs')


def main():
    source=ROOT/'data/JanusCode-800K'
    snapshot=json.loads((source/'snapshot.json').read_text())
    files=[f for f in snapshot['files'] if f.endswith('.parquet')]
    out=ROOT/'data/manifests/janus/files';out.mkdir(parents=True,exist_ok=True)
    while True:
        for filename in files:
            path=source/filename
            index=out/(path.stem+'.sqlite')
            if path.exists() and not index.with_suffix('.complete.json').exists():
                result=audit_file(('janus',str(path),snapshot['revision'],str(index)))
                print(json.dumps(result),flush=True)
        results=[json.loads(p.read_text()) for p in out.glob('*.complete.json')]
        summary=dict(dataset='janus',revision=snapshot['revision'],
                     state='ingestion_audited' if len(results)==len(files) else 'partial_ingestion_audited',
                     completed_files=len(results),total_files=len(files),
                     completed_rows=sum(r['rows'] for r in results),files=results,
                     pending=['message_input_target_contract','token_lengths','benchmark_contamination',
                              'global_duplicate_groups','common_eligibility','visibility_support','frozen_split'])
        atomic_json(ROOT/'res/selection_v2/reports/janus_audit_incremental.json',summary)
        if len(results)==len(files):break
        time.sleep(30)
    p=ROOT/'res/selection_v2/runs/status/06_audit_janus_incremental.json'
    status=json.loads(p.read_text());status.update(state='succeeded',finished_at=time.time(),returncode=0)
    atomic_json(p,status)


if __name__=='__main__':main()
