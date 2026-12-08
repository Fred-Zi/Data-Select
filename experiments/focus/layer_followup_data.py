"""Small CPU-only, template-disjoint controlled dataset; never natural-source evidence."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image

from layer_study_cpu import subprocess_render, valid_render
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/layers/template_disjoint_v2')
ATTRS=['text','color','position','structure']
FAMILIES={
 'chart':['vbars','hbars','line','area','step','scatter','errorbar','lollipop'],
 'web':['catalog','sidebar','article','timeline','dashboard','table','profile','pricing']}
SCOPE='controlled synthetic template-disjoint validation, not Janus/Vinci or natural-source validation'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def budget():
    # This is a bounded CPU asset task, not a relaxation of the GPU 100 GiB gate.
    if shutil.disk_usage(ROOT).free<2*1024**3:raise RuntimeError('CPU preparation reserve: require >=2 GiB')
    used=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if used>128*1024**2:raise RuntimeError('CPU asset budget exceeded: 128 MiB')


def split_of(task,family):
    ordered=sorted(FAMILIES[task],key=lambda f:hashlib.sha256(('layer-v2-split-20261031/'+task+'/'+f).encode()).hexdigest())
    return 'dev' if family in ordered[:4] else 'test'


def span(code,marker,value):
    start=code.index(marker)+len(marker)
    assert code[start:start+len(value)]==value
    return [start,start+len(value)]


def chart_source(family,scene,attr,side):
    rng=random.Random('layer-v2/'+family+'/'+str(scene))
    vals=[rng.randint(2,8) for _ in range(4)]
    title=f'{family.upper()} ALPHA {scene:02d}'
    if attr=='text' and side=='b':title=title.replace('ALPHA','OMEGA')
    color='#2678b8' if not(attr=='color' and side=='b') else '#c74838'
    pos='0.12' if not(attr=='position' and side=='b') else '0.72'
    layout='row' if not(attr=='structure' and side=='b') else 'column'
    draw={
     'vbars':"ax.bar(x, y, color=c, width=0.6)",
     'hbars':"ax.barh(x, y, color=c, height=0.6)",
     'line':"ax.plot(x, y, color=c, marker='o', linewidth=2)",
     'area':"ax.fill_between(x, y, color=c, alpha=0.85)",
     'step':"ax.step(x, y, color=c, where='mid', linewidth=3)",
     'scatter':"ax.scatter(x, y, color=c, s=[70, 110, 150, 190], marker='s')",
     'errorbar':"ax.errorbar(x, y, yerr=[0.5, 1, 0.7, 0.8], color=c, marker='o', capsize=5)",
     'lollipop':"ax.vlines(x, 0, y, color=c, linewidth=3)\n    ax.scatter(x, y, color=c, s=90)"}[family]
    code=f'''import matplotlib.pyplot as plt
TITLE = {title!r}
PRIMARY = {color!r}
NOTE_X = {pos}
LAYOUT = {layout!r}
fig = plt.figure(figsize=(8, 5), dpi=100)
fig.suptitle(TITLE, fontfamily='monospace', fontsize=18, y=0.97)
boxes = [[0.10, 0.22, 0.35, 0.60], [0.60, 0.22, 0.35, 0.60]] if LAYOUT == 'row' else [[0.15, 0.57, 0.75, 0.26], [0.15, 0.20, 0.75, 0.26]]
for panel, box in enumerate(boxes):
    ax = fig.add_axes(box)
    x = [1, 2, 3, 4]
    y = {vals!r} if panel == 0 else {list(reversed(vals))!r}
    c = PRIMARY if panel == 0 else '#777777'
    {draw}
    ax.set_title('Panel A' if panel == 0 else 'Panel B', fontsize=11)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 5, 10])
fig.text(NOTE_X, 0.06, 'Note', fontsize=14)
plt.show()
'''
    marker,value={'text':('TITLE = ',repr(title)),'color':('PRIMARY = ',repr(color)),
                  'position':('NOTE_X = ',pos),'structure':('LAYOUT = ',repr(layout))}[attr]
    return code,span(code,marker,value)


def web_source(family,scene,attr,side):
    title=f'{family.upper()} ALPHA {scene:02d}'
    if attr=='text' and side=='b':title=title.replace('ALPHA','OMEGA')
    color='#2678b8' if not(attr=='color' and side=='b') else '#c74838'
    pos='96' if not(attr=='position' and side=='b') else '576'
    layout='row' if not(attr=='structure' and side=='b') else 'column'
    a,b=scene+11,scene*3+20
    bodies={
      'catalog':f'<div class="pane"><b>Collection {a}</b><div class="tiles"><span class="accent">Book</span><span>Print {b}</span></div></div><div class="pane"><b>Featured</b><p>Studio edition</p></div>',
      'sidebar':f'<aside class="pane"><b>Navigation</b><p class="accent">Overview {a}</p><small>Archive {b}</small></aside><section class="pane"><b>Workspace</b><p>Recent activity</p></section>',
      'article':f'<article class="pane"><b>Field notes {a}</b><p>Designing quiet spaces.</p><small class="accent">Read story</small></article><aside class="pane"><b>Related {b}</b><p>Materials and light.</p></aside>',
      'timeline':f'<section class="pane"><b>Milestone {a}</b><p class="accent">Phase one complete</p></section><section class="pane"><b>Milestone {b}</b><p>Phase two planned</p></section>',
      'dashboard':f'<section class="pane"><b>Visitors</b><h2 class="accent">{a*41}</h2><small>This week</small></section><section class="pane"><b>Orders</b><h2>{b*7}</h2><small>This month</small></section>',
      'table':f'<section class="pane"><b>Inventory {a}</b><table><tr class="accent"><td>Item</td><td>Count</td></tr><tr><td>Pens</td><td>{b}</td></tr><tr><td>Books</td><td>{a}</td></tr></table></section><section class="pane"><b>Warehouse</b><p>North depot</p></section>',
      'profile':f'<section class="pane"><b>Member {a}</b><div class="avatar accent">JD</div><small>Product designer</small></section><section class="pane"><b>Portfolio {b}</b><p>Selected projects</p></section>',
      'pricing':f'<section class="pane"><b>Basic</b><h2 class="accent">${a}</h2><small>Monthly plan</small></section><section class="pane"><b>Studio</b><h2>${b}</h2><small>Team plan</small></section>'}
    code=f'''<!doctype html><html><head><meta charset="utf-8"><style>
:root {{ --primary:{color}; --direction:{layout}; --note-left:{pos}px; }}
* {{box-sizing:border-box}} body {{margin:0;background:#fafafa;color:#242424;font:16px Arial}}
h1 {{position:absolute;left:60px;top:26px;margin:0;font:25px monospace}}
.main {{position:absolute;left:60px;top:105px;width:680px;height:288px;display:flex;flex-direction:var(--direction);gap:16px}}
.pane {{flex:1;min-width:0;min-height:0;padding:12px;border:1px solid #bbb;background:white;overflow:hidden}}
.pane p {{margin:8px 0}} .pane h2 {{margin:6px 0;font-size:26px}}
.accent {{background:var(--primary);color:white;padding:4px 8px}}
.tiles {{display:flex;gap:12px;margin-top:20px}} table {{margin-top:5px;width:100%;border-collapse:collapse;font-size:14px}} td {{padding:3px}}
.avatar {{display:inline-block;border-radius:50%;margin:10px;width:45px;height:45px;text-align:center;padding-top:13px}}
.note {{position:absolute;left:var(--note-left);top:452px;font-size:18px}}
</style></head><body><h1>{title}</h1><main class="main">{bodies[family]}</main><div class="note">Note</div></body></html>
'''
    marker,value={'text':('<h1>',title),'color':('--primary:',color),
                  'position':('--note-left:',pos),'structure':('--direction:',layout)}[attr]
    return code,span(code,marker,value)


def prepare(task):
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH','/home/xzy/.cache/ms-playwright')
    ROOT.mkdir(parents=True,exist_ok=True);pairs=[]
    for family in FAMILIES[task]:
        for scene in range(12):
            budget();attr=ATTRS[scene%4];key=f'{task}_{family}_{scene:02d}_{attr}'
            folder=ROOT/'pairs'/key;folder.mkdir(parents=True,exist_ok=True)
            pair=dict(id=key,task=task,attribute=attr,template_family=task+'/'+family,
                scene_family=task+'/'+family+'/'+str(scene),split=split_of(task,family),
                source='controlled_synthetic_v2',scope=SCOPE)
            sources=[]
            for side in ['a','b']:
                code,loc=(chart_source if task=='chart' else web_source)(family,scene,attr,side)
                sources.append((code,loc))
                src=folder/(side+('.py' if task=='chart' else '.html'))
                if src.exists():assert src.read_text()==code,'Resume source changed; use a new dataset version'
                else:src.write_text(code)
                image=folder/(side+'.png')
                if not valid_render(image):subprocess_render(src,task,image)
                with Image.open(image) as im:assert im.size==(800,500)
                pair[side]=dict(code=str(src),image=str(image),attribute_span=loc,
                    code_sha256=sha(src),image_sha256=sha(image))
            (a,sa),(b,sb)=sources
            assert a[:sa[0]]==b[:sb[0]] and a[sa[1]:]==b[sb[1]:]
            aa,bb=[np.asarray(Image.open(pair[s]['image']).convert('RGB')) for s in ['a','b']]
            change=np.any(aa!=bb,axis=-1)
            assert change.any(),f'Invisible change: {key}'
            mask=folder/'changed_pixels.png';Image.fromarray(change.astype('uint8')*255).save(mask)
            pair.update(changed_mask=str(mask),change_fraction=float(change.mean()))
            if attr!='text':
                texts=[Counter(t['text'] for t in json.loads(Path(pair[s]['image']).with_suffix('.render.json').read_text())['texts']) for s in ['a','b']]
                assert texts[0]==texts[1],f'Unexpected text-content change: {key}'
            pairs.append(pair)
            atomic_json(ROOT/f'{task}_partial.json',dict(state='building',pairs=pairs,scope=SCOPE))
            print('prepared',key,pair['split'],flush=True)
    atomic_json(ROOT/f'{task}_complete.json',dict(state='completed',pairs=pairs,scope=SCOPE))


def finalize():
    pairs=[]
    for task in FAMILIES:
        data=json.loads((ROOT/f'{task}_complete.json').read_text());assert data['state']=='completed'
        pairs+=data['pairs']
    assert len(pairs)==192
    ids=[p['id'] for p in pairs];assert len(ids)==len(set(ids))
    split_groups={s:{p['template_family'] for p in pairs if p['split']==s} for s in ['dev','test']}
    assert not(split_groups['dev']&split_groups['test'])
    image_sets={s:{p[k]['image_sha256'] for p in pairs if p['split']==s for k in ['a','b']} for s in ['dev','test']}
    assert not(image_sets['dev']&image_sets['test'])
    for split in ['dev','test']:
        selected=[p for p in pairs if p['split']==split]
        counts=Counter((p['task'],p['attribute']) for p in selected)
        assert len(selected)==96 and len(counts)==8 and set(counts.values())=={12}
        path=ROOT/f'{split}_manifest.json'
        value=dict(state='completed',split=split,scope=SCOPE,pairs=selected,
            templates=sorted(split_groups[split]),scene_count=len(selected),
            limitation='8 template clusters per split; shared renderer scaffolding; not natural-source generalization')
        if path.exists():assert json.loads(path.read_text())==value,'Frozen split cannot be overwritten'
        else:atomic_json(path,value)
        # Separate evaluator roots prevent dev/test outcomes from being mixed.
        stage=ROOT/split/'pairs/manifest.json'
        if stage.exists():assert json.loads(stage.read_text())==value
        else:atomic_json(stage,value)
    # Reuse the existing same-output evaluator, in this separate result root.
    atomic_json(ROOT/'pairs/manifest.json',dict(state='completed',pairs=pairs,scope=SCOPE))
    audit=dict(state='passed',pairs=192,scenes=192,templates=16,dev_pairs=96,test_pairs=96,
        dev_test_template_overlap=0,dev_test_exact_image_overlap=0,
        scope=SCOPE,seed='layer-v2-split-20261031',
        manifest_sha256={s:sha(ROOT/f'{s}_manifest.json') for s in ['dev','test']},
        caveat='Template-disjoint within synthetic generators only; no power or natural-source claim')
    atomic_json(ROOT/'split_audit.json',audit);print(json.dumps(audit),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['chart','web','finalize'],required=True)
    a=ap.parse_args()
    finalize() if a.task=='finalize' else prepare(a.task)
