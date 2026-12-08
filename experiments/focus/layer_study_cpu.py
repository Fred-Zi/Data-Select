"""CPU-only paired rendering and same-output metrics for layer interventions."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/layers/nonhuman_v1')
HERE=Path(__file__).resolve()
PYTHON=sys.executable


def strip(code,task):
    matches=re.findall(r'```[^\n]*\n(.*?)```',code,re.S)
    return max(matches,key=len).strip() if matches else code.strip()


def render(code_path,task,out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    status=out.with_suffix('.render.json')
    try:
        code=strip(Path(code_path).read_text(),task)
        texts=[]
        if task=='chart':
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.text import Text
            plt.show=lambda *a,**k:None
            plt.savefig=lambda *a,**k:None
            np.random.seed(42)
            original_save=matplotlib.figure.Figure.savefig
            matplotlib.figure.Figure.savefig=lambda *a,**k:None
            try:exec(compile(code,str(code_path),'exec'),{'plt':plt,'np':np,'__name__':'__main__'})
            finally:matplotlib.figure.Figure.savefig=original_save
            fig=plt.gcf()
            if not fig.axes:raise ValueError('No chart axes')
            fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
            for text in fig.findobj(Text):
                if not text.get_visible() or not text.get_text().strip():continue
                b=text.get_window_extent(renderer)
                if b.x1<=0 or b.x0>=w or b.y1<=0 or b.y0>=h:continue
                texts.append(dict(text=text.get_text(),bbox=[b.x0/w,(h-b.y1)/h,b.x1/w,(h-b.y0)/h]))
            original_save(fig,out,dpi=fig.dpi)
            plt.close('all')
        else:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True,args=['--disable-gpu','--no-sandbox'])
                page=browser.new_page(viewport={'width':800,'height':500},device_scale_factor=1)
                page.route('**/*',lambda route: route.abort() if route.request.url.startswith(('http:','https:')) else route.continue_())
                page.set_content(code,wait_until='load',timeout=20000)
                page.evaluate('document.fonts.ready')
                texts=page.evaluate('''() => {
                  let out=[], walk=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT),n;
                  while(n=walk.nextNode()) {
                    if(!n.textContent.trim()||['SCRIPT','STYLE'].includes(n.parentElement.tagName))continue;
                    let el=n.parentElement,st=getComputedStyle(el),hidden=false;
                    for(let a=el;a;a=a.parentElement){let c=getComputedStyle(a);if(c.display==='none'||c.visibility==='hidden'||Number(c.opacity)===0)hidden=true;}
                    if(hidden)continue;
                    let r=document.createRange();r.selectNodeContents(n);let b=r.getBoundingClientRect();
                    if(b.width<=0||b.height<=0||b.right<=0||b.left>=800||b.bottom<=0||b.top>=500)continue;
                    out.push({text:n.textContent.trim(),bbox:[b.left/800,b.top/500,b.right/800,b.bottom/500]});
                  } return out; }''')
                page.screenshot(path=str(out),full_page=False,animations='disabled')
                browser.close()
        atomic_json(status,dict(state='rendered',texts=texts,image=str(out),code=str(code_path),
                    scope='renderer_text_proxy_not_ocr_or_human_visibility_ground_truth'))
    except Exception as exc:
        atomic_json(status,dict(state='failed',error=repr(exc),code=str(code_path)))
        raise


class RenderInfrastructureError(RuntimeError):
    """Browser failures are not evidence that model-generated code is invalid."""


def subprocess_render(code,task,out):
    for attempt in range(3):
        p=subprocess.run([PYTHON,str(HERE),'--mode','render','--code',str(code),'--task',task,'--image',str(out)],
            cwd=str(Path(code).parent),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,timeout=65)
        if not p.returncode:
            result=json.loads(Path(out).with_suffix('.render.json').read_text())
            with Image.open(out) as im:im.verify()
            return result
        transient=any(s in p.stderr for s in ['Unable to capture screenshot','Target page, context or browser has been closed','Browser closed unexpectedly','BrowserType.launch:'])
        if not transient:raise RuntimeError(p.stderr[-1500:])
        if attempt==2:raise RenderInfrastructureError(p.stderr[-1500:])
        print('retry browser infrastructure',str(out),attempt+1,flush=True)


def valid_render(image):
    try:
        state=json.loads(image.with_suffix('.render.json').read_text())
        if state.get('state')!='rendered':return False
        with Image.open(image) as im:im.verify()
        return True
    except (OSError,ValueError):return False


def chart_code(seed,attribute,side):
    values=[3+(seed%3),6+(seed%2),4+(seed%4)]
    title=f'ALPHA {seed:02d}' if not(attribute=='text' and side=='b') else f'OMEGA {seed:02d}'
    color='#2678b8' if not(attribute=='color' and side=='b') else '#c74838'
    pos='0.08' if not(attribute=='position' and side=='b') else '0.65'
    call='bar' if not(attribute=='structure' and side=='b') else 'plot'
    code=f'''import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
fig.subplots_adjust(left=0.12, right=0.95, bottom=0.15, top=0.85)
ax.{call}([1, 2, 3], {values!r}, color={color!r})
ax.set_xlim(0.4, 3.6)
ax.set_ylim(0, 12)
ax.set_xticks([1, 2, 3], ['A', 'B', 'C'])
ax.set_title({title!r}, fontfamily='monospace', fontsize=20)
ax.set_xlabel('Group')
ax.set_ylabel('Value')
ax.text({pos}, 0.92, 'Note', transform=ax.transAxes, fontsize=12)
plt.show()
'''
    needle={'text':title,'color':color,'position':pos,'structure':call}[attribute]
    start=code.index(needle) if attribute!='structure' else code.index('ax.'+call)+3
    return code,[start,start+len(needle)]


def web_code(seed,attribute,side):
    title=f'ALPHA {seed:02d}' if not(attribute=='text' and side=='b') else f'OMEGA {seed:02d}'
    color='#2678b8' if not(attribute=='color' and side=='b') else '#c74838'
    pos='64' if not(attribute=='position' and side=='b') else '512'
    direction='row' if not(attribute=='structure' and side=='b') else 'column'
    code=f'''<!doctype html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; }} body {{ margin:0;background:white;color:#222;font-family:Arial; }}
h1 {{ margin:32px 64px;font:32px monospace; }}
.cards {{ display:flex;flex-direction:{direction};gap:16px;margin:30px 64px; }}
.card {{ width:180px;height:70px;background:{color};color:white;padding:24px;font-size:18px; }}
.note {{ position:absolute;top:410px;left:{pos}px;font-size:18px; }}
</style></head><body><h1>{title}</h1><div class="cards"><div class="card">Item {seed+1}</div><div class="card">Item {seed+2}</div></div><div class="note">Note</div></body></html>
'''
    needle={'text':title,'color':color,'position':pos,'structure':direction}[attribute]
    start=code.index('left:'+needle)+5 if attribute=='position' else code.index(needle)
    return code,[start,start+len(needle)]


def prepare():
    pairs=[]
    # Pair ordering balances task/attribute in every consecutive group of eight.
    for seed in range(10):
        for task in ['chart','web']:
            for attr in ['text','color','position','structure']:
                key=f'{task}_{seed:02d}_{attr}'
                d=ROOT/'pairs'/key;d.mkdir(parents=True,exist_ok=True)
                pair=dict(id=key,task=task,attribute=attr,scene_family=f'{task}_{seed:02d}',
                    template_family=task,split='exploratory_dev',source='controlled_synthetic_not_Janus_or_Vinci',
                    independent_template_count=2)
                for side in ['a','b']:
                    code,span=(chart_code if task=='chart' else web_code)(seed,attr,side)
                    src=d/(side+('.py' if task=='chart' else '.html'));src.write_text(code)
                    image=d/(side+'.png')
                    if not valid_render(image):subprocess_render(src,task,image)
                    if Image.open(image).size!=(800,500):raise ValueError('Unexpected reference canvas')
                    pair[side]=dict(code=str(src),image=str(image),attribute_span=span,
                        code_sha256=hashlib.sha256(code.encode()).hexdigest())
                a=np.asarray(Image.open(pair['a']['image']).convert('RGB'))
                b=np.asarray(Image.open(pair['b']['image']).convert('RGB'))
                change=np.any(a!=b,axis=-1)
                if not change.any():raise ValueError(f'Invisible perturbation {key}')
                mask=d/'changed_pixels.png';Image.fromarray(change.astype('uint8')*255).save(mask)
                pair.update(change_fraction=float(change.mean()),changed_mask=str(mask))
                pairs.append(pair)
                # Atomic partial manifest lets CPU preparation overlap early GPU pilots.
                atomic_json(ROOT/'pairs/manifest.json',dict(state='building',pairs=pairs,formal_test=False))
                print('prepared',key,flush=True)
    old=[]
    p=Path('/storage/zjs/res/perturb_exp')
    for task,folder,variant in [('chart','charts','perturb_type'),('web','webpages','perturb_text'),('web','webpages','perturb_color')]:
        for d in sorted((p/folder).iterdir()):
            a,b=d/'original.png',d/(variant+'.png')
            if not(a.exists() and b.exists()):continue
            ia,ib=Image.open(a).convert('RGB'),Image.open(b).convert('RGB')
            same=ia.size==ib.size
            delta=float(np.mean(np.abs(np.asarray(ia,dtype=float)-np.asarray(ib,dtype=float)))/255) if same else None
            old.append(dict(task=task,id=d.name,variant=variant,same_shape=same,mean_rgb_change=delta,
                scope='historical_benchmark_exploration_not_new_heldout_test'))
    atomic_json(ROOT/'historical_pair_audit.json',dict(pairs=old,total=len(old)))
    atomic_json(ROOT/'pairs/manifest.json',dict(state='completed',pairs=pairs,formal_test=False,
        total_pairs=len(pairs),scene_families=20,template_families=2,
        limitation='Parameterized exploratory synthetic pairs, not 80 independent templates or natural-source validation'))


def words(text):return re.findall(r'\w+',text.casefold())


def f1(a,b):
    a,b=Counter(a),Counter(b)
    den=sum(a.values())+sum(b.values())
    return 2*sum((a&b).values())/den if den else 1.


def metrics(pair,code,png,rendered,reference,clip_embed):
    sys.path.insert(0,'/storage/zjs/code/eval_infer')
    from treebleu import score,treebleu
    from treebleu_html import html_treebleu
    refcode=Path(reference['code']).read_text();generated=Path(code).read_text()
    tree=score(generated,refcode) if pair['task']=='chart' else html_treebleu(refcode,generated)
    raw=treebleu(re.findall(r'\w+|[^\w\s]',refcode),re.findall(r'\w+|[^\w\s]',generated))
    ref=json.loads(Path(reference['image']).with_suffix('.render.json').read_text())
    rt=[w for t in ref['texts'] for w in words(t['text'])]
    gt=[w for t in rendered.get('texts',[]) for w in words(t['text'])]
    fine=f1(rt,gt)
    def note(items):return next((t['bbox'] for t in items if t['text'].strip()=='Note'),None)
    rb,gb=note(ref['texts']),note(rendered.get('texts',[]))
    pos=max(0.,1-float(np.mean(np.abs(np.array(rb)-np.array(gb))))) if rb and gb else 0.
    def palette(image):
        a=np.asarray(Image.open(image).convert('RGB').resize((128,80)),dtype=float)/255
        h=np.histogramdd(a.reshape(-1,3),bins=8,range=[(0,1)]*3)[0].ravel()
        return h/h.sum()
    color=float(np.minimum(palette(png),palette(reference['image'])).sum())
    clip=float(clip_embed(png)@clip_embed(reference['image']))
    full=float(clip_embed(png,True)@clip_embed(reference['image'],True))
    return dict(treebleu=tree,code_bleu=raw,clip=clip,clip_fullcanvas=full,
        text_f1=fine,note_position=pos,color_hist_intersection=color)


def load_clip_embedding():
    import torch
    import clip
    torch.set_num_threads(4)
    model,pre=clip.load('/home/xzy/.cache/clip/ViT-B-32.pt',device='cpu',jit=False)
    model.eval();cache={}
    def embedding(path,full_canvas=False):
        key=(str(path),full_canvas)
        if key not in cache:
            im=Image.open(path).convert('RGB')
            if full_canvas:
                # Pad to square before the native CLIP transform so its center
                # crop cannot silently discard edges of the source canvas.
                edge=max(im.size);im=ImageOps.pad(im,(edge,edge),color='white')
            with torch.inference_mode():v=model.encode_image(pre(im).unsqueeze(0)).float()[0]
            cache[key]=(v/v.norm()).numpy()
        return cache[key]
    return embedding


def evaluate(run):
    embedding=load_clip_embedding()
    manifest=json.loads((ROOT/'pairs/manifest.json').read_text())
    pairs={p['id']:p for p in manifest['pairs']}
    source=ROOT/'generations'/run;dest=ROOT/'evaluations'/run;dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(source.glob('*.json')):
        result=json.loads(path.read_text());pair=pairs[result['pair']]
        output=dest/path.name
        if output.exists():rows.append(json.loads(output.read_text()));continue
        code=dest/(path.stem+('.py' if pair['task']=='chart' else '.html'))
        code.write_text(strip(result['text'],pair['task']))
        png=dest/(path.stem+'.png')
        row={k:v for k,v in result.items() if k!='text'}
        try:
            rendered=subprocess_render(code,pair['task'],png)
            row['render_state']='rendered'
        except RenderInfrastructureError:
            raise
        except Exception as e:
            row.update(render_state='failed',render_error=repr(e))
            for s in ['a','b']:row[s]={m:0. for m in ['treebleu','code_bleu','clip','clip_fullcanvas','text_f1','note_position','color_hist_intersection']}
        if row['render_state']=='rendered':
            # Metric infrastructure errors must abort/retry; never silently turn
            # them into a model rendering failure or a zero score.
            for s in ['a','b']:row[s]=metrics(pair,code,png,rendered,pair[s],embedding)
        atomic_json(output,row);rows.append(row);print('evaluated',path.name,row['render_state'],flush=True)
    atomic_json(dest/'summary.json',dict(run=run,n=len(rows),rendered=sum(r['render_state']=='rendered' for r in rows),
        truncated=sum(r.get('truncated',False) for r in rows),rows=rows,
        clip_protocol='clip: native center crop; clip_fullcanvas: white square padding before native transform',
        fine_metrics='renderer text proxy, generic palette, Note-anchor position; not OCR/human GT'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['prepare','render','evaluate'],required=True)
    ap.add_argument('--code');ap.add_argument('--task');ap.add_argument('--image');ap.add_argument('--run')
    args=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    if args.mode=='prepare':prepare()
    elif args.mode=='render':
        signal.alarm(60);render(args.code,args.task,args.image)
    else:evaluate(args.run)


if __name__=='__main__':main()
