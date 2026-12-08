"""CPU acceptance checks, including frozen selection and known-positive/null fixtures.

Fixtures live only in a temporary directory and never become experiment results.
"""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

import layer_followup as f
from layer_followup_data import ROOT, sha
from runtime import atomic_json


def fixture(root,case):
    dev=root/'dev';test=root/'test';queue=root/'queue'
    for split in ['dev','test']:
        pairs=[]
        for task in ['chart','web']:
            for family in range(4):
                for i,attr in enumerate(['text','color','position','structure']):
                    pairs.append(dict(id=f'{split}_{task}_{family}_{attr}',task=task,attribute=attr,
                        template_family=f'{task}/{split}_family{family}',scene_family=f'{split}/{task}/{family}/{i}'))
        atomic_json(root/f'{split}_manifest.json',dict(state='completed',split=split,pairs=pairs,
            templates=sorted({p['template_family'] for p in pairs}),scope='SOFTWARE TEST FIXTURE, NOT EXPERIMENT'))
        for layer in [-1,6,18,30]:
            run='baseline' if layer<0 else f'layer_{layer:02d}'
            for p in pairs:
                noise=.001*int(p['id'].split('_')[2])
                for recipient,donor in [('a','b'),('b','a')]:
                    row=dict(pair=p['id'],task=p['task'],attribute=p['attribute'],recipient=recipient,donor=donor,
                        render_state='rendered',truncated=False,max_new_tokens=f.MAX_NEW)
                    row[recipient]={m:.8 for m in f.METRICS};row[donor]={m:.5 for m in f.METRICS}
                    if layer>=0:
                        for metric in f.METRICS:
                            delta=.03+noise
                            if metric=='clip_fullcanvas':delta=(.30 if layer==18 else .05 if layer==6 else 0)+noise
                            if metric=='text_f1':
                                if case=='identical_layer':delta=(.30 if layer==18 else .05)+noise
                                else:delta=(.30 if layer==6 else .05 if layer==18 else 0)+noise
                                if case=='one_sided' and split=='test':delta=(.04 if layer==6 else .15 if layer==18 else 0)+noise
                            row[donor][metric]+=delta;row[recipient][metric]-=delta
                    atomic_json(root/split/'evaluations'/run/f"{p['id']}_{recipient}.json",row)
    atomic_json(root/'preregistered_design.json',dict(scope='SOFTWARE TEST FIXTURE',scripts=f.code_hashes()))
    atomic_json(root/'candidate_shortlist.json',dict(layers=[6,18,30],dev_manifest_sha256=sha(root/'dev_manifest.json')))
    with patch.multiple(f,DATA=root,DEV=dev,TEST=test,QUEUE=queue),patch.object(f,'publish_progress',lambda:None):
        f.freeze()
        protocol=f.read(root/'frozen_test_protocol.json')
        assert protocol['primary_D']==(18 if case=='identical_layer' else 6)
        for p in queue.glob('*.json'):
            job=f.read(p)
            if job['kind']=='gpu':assert job['min_free_gib']==100
        f.test_report()
        result=f.read(root/'test_results.json')
        assert result['template_clusters']==8,'Directions must not be treated as independent samples'
        assert result['double_dissociation_supported']==(case=='positive'),result
        # Changes to a frozen test manifest must be rejected, not silently adopted.
        path=root/'test_manifest.json';data=f.read(path);data['tampered']=True;atomic_json(path,data)
        try:f.freeze()
        except AssertionError:pass
        else:raise AssertionError('Freeze accepted a changed test manifest')
    return dict(case=case,expected_support=case=='positive',passed=True,template_clusters=8)


def main():
    dev=f.read(ROOT/'dev_manifest.json');test=f.read(ROOT/'test_manifest.json')
    assert not(set(dev['templates'])&set(test['templates']))
    checked=0
    for pair in dev['pairs']+test['pairs']:
        arrays=[];codes=[]
        for side in ['a','b']:
            value=pair[side]
            assert sha(value['code'])==value['code_sha256'] and sha(value['image'])==value['image_sha256']
            im=Image.open(value['image']).convert('RGB');assert im.size==(800,500)
            arrays.append(np.asarray(im));codes.append(Path(value['code']).read_text())
        mask=np.asarray(Image.open(pair['changed_mask']).convert('L'))>0
        assert mask.any() and np.array_equal(mask,np.any(arrays[0]!=arrays[1],axis=-1))
        (lo,hi),(lo2,hi2)=[pair[s]['attribute_span'] for s in ['a','b']]
        assert codes[0][:lo]==codes[1][:lo2] and codes[0][hi:]==codes[1][hi2:]
        checked+=1
    cases=[]
    with tempfile.TemporaryDirectory(prefix='layer-followup-acceptance-') as temp:
        for case in ['positive','one_sided','identical_layer']:
            cases.append(fixture(Path(temp)/case,case))
        oracle=Path(temp)/'oracle_render'
        selected=[next(p for p in dev['pairs'] if p['task']==task) for task in ['chart','web']]
        atomic_json(oracle/'pairs/manifest.json',dict(state='completed',pairs=selected))
        for pair in selected:
            for recipient,donor in [('a','b'),('b','a')]:
                atomic_json(oracle/'generations/oracle'/f"{pair['id']}_{recipient}.json",dict(
                    text=Path(pair[recipient]['code']).read_text(),pair=pair['id'],task=pair['task'],
                    attribute=pair['attribute'],recipient=recipient,donor=donor,truncated=False,
                    scope='SOFTWARE ORACLE SELF-RENDER CHECK, NOT MODEL OUTPUT'))
        with patch.object(f,'publish_progress',lambda:None):f.evaluate(oracle,'oracle')
        oracle_rows=f.eval_rows(oracle,'oracle');assert len(oracle_rows)==4
        for row in oracle_rows:
            scores=row[row['recipient']]
            assert set(f.METRICS)<=scores.keys()
            assert all(abs(scores[m]-1)<1e-5 for m in f.METRICS),scores
    result=dict(state='passed',data_pairs_checked=checked,fixtures=cases,
        scope='Implementation acceptance only; fixture outcomes are not experimental evidence',
        test_manifest_tamper_rejected=True,all_fixture_GPU_specs_keep100GiB=True,
        oracle_chart_and_web_render_metrics_checked=4,
        code_sha256=f.code_hashes())
    atomic_json(ROOT/'implementation_validation.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
