"""Reload final adapter and compare prediction, then evaluate the original held-out rows."""
import json,math,sqlite3
from pathlib import Path
import torch
from sft_utils import initialize,loss_sum,probe
from contract import processor
from ppl_data import read,write
with torch.inference_mode():
    k=read('selected_ids/done.json')['K'];d=Path('adapters/mixed')/str(k)/'sft'
    done=read(d/'done.json');assert done['unique_seen']==k and done['final_params']!=done['base_init']
    model,base=initialize(adapter=d/'adapter');model.eval();p=processor()
    dev=[json.loads(line) for line in Path('manifests/mixed/dev.jsonl').read_bytes().splitlines()]
    ref=read(d/'pre_reload_probe.json');now=probe(dev[0],base,p)
    assert ref['tokens']==now['tokens'] and ref['logit_argmax']==now['logit_argmax']
    db=sqlite3.connect('file:scores/ppl.sqlite?mode=ro',uri=True);rows=[]
    for r in dev:
        old,n=db.execute('select nll,n from scores where subset=2 and key=?',(r['record_key'],)).fetchone()
        assert n==r['gt_tokens']
        rows.append(dict(key=r['record_key'],tokens=n,base_nll=old,adapter_nll=float(loss_sum(r,base,p))/n))
    assert len(rows)==64 and all(math.isfinite(x['adapter_nll']) for x in rows)
    avg=lambda key:sum(x[key]*x['tokens'] for x in rows)/sum(x['tokens'] for x in rows)
    write('logs/epoch_verified.json',dict(updated_samples=k,reloaded_probe=now,base_dev_nll=avg('base_nll'),adapter_dev_nll=avg('adapter_nll'),dev=rows))
