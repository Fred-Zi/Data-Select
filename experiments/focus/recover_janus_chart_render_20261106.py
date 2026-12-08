"""Resume frozen chart evaluation after non-UTF8 child-log decoding failures.

Only decoding of captured stdout/stderr changes. Generated code, rendering,
exit codes, TreeBLEU, sample denominator and frozen evaluators stay identical.
"""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import legacy_holdout_eval_20261106 as reference
from runtime import atomic_json


class DecodeSafeSubprocess:
    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def run(*args, **kwargs):
        if kwargs.get('text') or kwargs.get('universal_newlines'):
            kwargs.setdefault('encoding', 'utf-8')
            kwargs.setdefault('errors', 'backslashreplace')
        return subprocess.run(*args, **kwargs)


def check_decoder():
    result = DecodeSafeSubprocess.run(
        [sys.executable, '-c',
         "import os,sys;os.write(1,b'out\\xff');os.write(2,b'err\\xfc');sys.exit(7)"],
        capture_output=True, text=True)
    assert result.returncode == 7
    assert result.stdout == 'out\\xff' and result.stderr == 'err\\xfc'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', choices=['8500', 'final'], required=True)
    args = parser.parse_args()
    check_decoder()
    reference.protocol()
    if args.checkpoint == '8500':
        import eval_janus_checkpoint_20261106 as checkpoint
        checkpoint.validate()
        reference.RUNS['janus'] = checkpoint.TAG
        original_job = '705_janus_ck8500_render_chart'
    else:
        original_job = '722_legacy_holdout_render_janus_chart'
    original_status = reference.HOME/'res/selection_v2/runs/status'/(original_job+'.json')
    assert reference.read(original_status)['state'] == 'failed'
    original_log = reference.HOME/'res/selection_v2/runs/logs'/(original_job+'.log')
    assert 'UnicodeDecodeError' in original_log.read_text()
    dest = reference.result_dir('rendered', 'chart', 'janus')
    provenance = {
        'repair': 'UTF-8 backslashreplace for captured child-process logs only',
        'started_at': datetime.now().astimezone().isoformat(),
        'recovery_script_sha256': reference.sha(__file__),
        'frozen_runner_sha256': reference.sha(reference.__file__),
        'protocol_sha256': reference.sha(reference.ROOT/'protocol.json'),
        'failed_job': original_job,
        'failed_status_sha256': reference.sha(original_status),
        'failed_log_sha256': reference.sha(original_log),
        'cached_sample_states': len(list(dest.glob('*.render.json'))),
        'generated_code_sha256': {
            p.name: reference.sha(p)
            for p in reference.result_dir('predictions', 'chart', 'janus').glob('*.py')},
        'state': 'running',
    }
    assert len(provenance['generated_code_sha256']) == 200
    atomic_json(dest/'log_decode_recovery.json', provenance)
    reference.subprocess = DecodeSafeSubprocess()
    reference.render('janus', 'chart')
    for name, digest in provenance['generated_code_sha256'].items():
        assert reference.sha(reference.result_dir('predictions', 'chart', 'janus')/name) == digest
    reference.protocol()
    provenance.update(state='completed', finished_at=datetime.now().astimezone().isoformat())
    atomic_json(dest/'log_decode_recovery.json', provenance)


if __name__ == '__main__':
    main()
