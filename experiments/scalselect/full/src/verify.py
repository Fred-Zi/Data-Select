import json, sqlite3
from catalog import *
c=dbopen();shards=plan();source=json.loads(P('configs/source_rows.json').read_text())
for s in source:
    d=c.execute('select expected, done from shards where si=?',(s['id'],)).fetchone()
    assert d==(s['source_rows'],1)
    assert c.execute('select count(*) from records where si=?',(s['id'],)).fetchone()[0]==s['source_rows']
for dev_file in ['configs/janus_visual_dev.jsonl','../manifests/vinci_dev.jsonl']:
    dev=list(map(json.loads,P(dev_file).open()))
    assert len(dev)==32
    for r in dev:
        if 'janus' in dev_file:assert r['images']
        for h in [r['code_hash'],*r['images']]:
            assert not c.execute('select 1 from seen where h=?',(h,)).fetchone()
selection=json.loads(P('progress/selection.json').read_text())
for p,d in selection.items():
    assert checksum(P('selected_ids')/(p+'.jsonl'))==d['selected_sha256']
    assert d['fallback']==max(0,d['K']-d['scorable'])
    assert d['validation']['topK_identical']
assert c.execute("select count(*) from records r join shards s on s.si=r.si where s.pool='janus' and r.sel=1 and images='[]'").fetchone()[0]==0
k=sum(d['K'] for d in selection.values());assert k==(sum(d['N'] for d in selection.values())+5)//10
coverage=json.loads(P('adapters/joint/coverage.json').read_text());assert coverage['unique_selected_seen']==k
reload=json.loads(P('adapters/joint/reload.json').read_text());assert reload['matches']
atomic('progress/verified.json',dict(selection=selection,coverage=coverage,reload=reload,adapter_sha256=checksum(P('adapters/joint/adapter_model.safetensors'))))
