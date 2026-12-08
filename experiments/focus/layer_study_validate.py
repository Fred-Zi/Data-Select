"""Readiness and metric discrimination checks, CPU-only."""
import json
from pathlib import Path
import sys
import time

from layer_study_cpu import ROOT, words, f1
from runtime import atomic_json


def main():
    deadline=time.time()+900
    while time.time()<deadline:
        p=ROOT/'pairs/manifest.json'
        data=json.loads(p.read_text()) if p.exists() else {}
        if len(data.get('pairs',[]))>=8:break
        time.sleep(3)
    else:raise TimeoutError('First eight paired references not ready')
    pairs=data['pairs'][:8]
    sys.path.insert(0,'/storage/zjs/code/eval_infer')
    from treebleu import score,treebleu
    from treebleu_html import html_treebleu
    rows=[]
    for pair in pairs:
        a,b=[Path(pair[s]['code']).read_text() for s in ['a','b']]
        scorer=score if pair['task']=='chart' else lambda x,y:html_treebleu(y,x)
        assert abs(scorer(a,a)-1)<1e-8
        aa,bb=[json.loads(Path(pair[s]['image']).with_suffix('.render.json').read_text()) for s in ['a','b']]
        assert aa['state']==bb['state']=='rendered'
        at=[w for t in aa['texts'] for w in words(t['text'])]
        bt=[w for t in bb['texts'] for w in words(t['text'])]
        assert f1(at,at)==1
        if pair['attribute']=='text':assert f1(at,bt)<1
        for side,code in [('a',a),('b',b)]:
            lo,hi=pair[side]['attribute_span'];assert 0<=lo<hi<=len(code)
        alo,ahi=pair['a']['attribute_span'];blo,bhi=pair['b']['attribute_span']
        assert a[:alo]==b[:blo],(pair['id'],'Candidate prefixes must match before the changed attribute')
        assert a[ahi:]==b[bhi:],(pair['id'],'Non-target source suffix changed')
        rows.append(dict(pair=pair['id'],task=pair['task'],attribute=pair['attribute'],
            reference_cross_treebleu=scorer(b,a),reference_cross_text_f1=f1(at,bt),
            visible_change_fraction=pair['change_fraction']))
    atomic_json(ROOT/'pilot_manifest.json',dict(pairs=pairs,scope='exploratory controlled pilot; two scene families, two renderer templates'))
    atomic_json(ROOT/'metric_validation.json',dict(state='passed',rows=rows,
        treebleu_sensitivity_warning='Python implementation normalizes string/number values; text/color/position changes may yield TreeBLEU=1. Such flat metrics cannot localize a processing layer.',
        text_metric='rendered text-object F1, not OCR or manual ground truth',
        formal_test=False))
    print(json.dumps(rows,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
