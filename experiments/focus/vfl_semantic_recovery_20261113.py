"""Resume unchanged code-only judging; explicitly account for invalid programs."""
import argparse
from collections import Counter
import time
from pathlib import Path

from vfl_size_common_20261113b import ROOT, RUNS, read, sha, guard, atomic_json, budget
from vfl_priority_20261113 import claim
from vfl_dev_judge_priority_20261113 import ordered_paths, summary

RECEIPT = ROOT / 'semantic_invalid_output_recovery.json'


def worker(split, index):
    guard()
    assert read(RECEIPT)['script_sha256'] == sha(__file__)
    import vfl_size_gpu_20261113b as frozen
    assert read(ROOT / 'judge_calibration.json')['state'] == 'passed'
    paths = ordered_paths()[0] if split == 'dev' else sorted((ROOT/split/'generations').glob('*/*.json'))
    assert len(paths) == 2112
    pairs = {p['id']: p for p in frozen.manifest(split)}
    vfl = None
    for path in paths:
        budget()
        dest = ROOT/split/'judge'/path.parent.name/path.name
        if dest.exists():
            continue
        with claim(ROOT/'priority_locks'/split/'judge'/(path.parent.name+'_'+path.stem+'.lock')) as owned:
            if not owned or dest.exists():
                continue
            row = read(path)
            assert row['protocol_sha256'] == sha(ROOT/'protocol.json')
            evaluation = read(ROOT/split/'evaluations'/path.parent.name/path.name)
            result = dict(pair=row['pair'], recipient=row['recipient'], layer=row['layer'], calibration_state='passed')
            if not evaluation['complete_valid_output']:
                result.update(judge_state='ineligible_incomplete_or_unrenderable',
                              render_state=evaluation['render_state'], truncated=row['truncated'],
                              reason='Not a complete executable output; no semantic model decision. Retain denominator; objective primary metrics remain0.')
                for side in ['a', 'b']:
                    result[side] = dict(state='ineligible_incomplete_or_unrenderable', property_equivalent=None,
                                        whole_scene_equivalent=None, unrelated_changes=None,
                                        reason=result['reason'])
            else:
                if vfl is None:
                    vfl = frozen.SizeVFL()
                pair = pairs[row['pair']]
                for side in ['a', 'b']:
                    result[side] = frozen.ask(vfl, pair['task'], pair['attribute'],
                                             Path(pair[side]['code']).read_text(), row['text'], path.stem+'/'+side)
                result['judge_state'] = 'model_evaluated'
            atomic_json(dest, result)
            atomic_json(ROOT/'progress'/f'semantic_recovery_{split}_{index}.json',
                        dict(last=str(dest), timestamp=time.time(), state=result['judge_state']))
            print('formal semantic', split, path.parent.name, path.stem, result['judge_state'], flush=True)
            if split == 'dev':
                summary()


def accounting(split):
    rows = [read(p) for p in (ROOT/split/'judge').glob('*/*.json')]
    counts = Counter('ineligible' if r.get('judge_state')=='ineligible_incomplete_or_unrenderable' else 'model_evaluated' for r in rows)
    value = dict(split=split,processed_outputs=len(rows),expected_outputs=2112,
                 model_evaluated_outputs=counts['model_evaluated'],ineligible_outputs=counts['ineligible'],
                 timestamp=time.time(),reason='Ineligible outputs have no semantic model decision; retain total denominator.')
    atomic_json(ROOT/f'{split}_semantic_accounting.json',value)
    if split == 'dev':
        summary()
        live=read(ROOT/'dev_semantic_live.json');live.update(value)
        atomic_json(ROOT/'dev_semantic_live.json',live)
    report=ROOT/f'{split}_results.json'
    if report.exists() and len(rows)==2112:
        original=ROOT/f'{split}_results_before_semantic_accounting.json'
        if not original.exists():atomic_json(original,read(report))
        d=read(report)
        d.update(model_judge_scored_outputs=counts['model_evaluated'],
                 model_judge_processed_outputs=len(rows),model_judge_ineligible_outputs=counts['ineligible'])
        atomic_json(report,d)
    print(value)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','accounting'])
    p.add_argument('--split',choices=['dev','test'],default='dev');p.add_argument('--worker',type=int,default=0)
    a=p.parse_args()
    if a.mode=='worker':worker(a.split,a.worker)
    else:accounting(a.split)
