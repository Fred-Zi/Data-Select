"""CPU reference construction with measured changed-pixel area calibration."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from vfl_size_common_20261113b import *


def source(task, family, attr, side, scale):
    seed = int(hashlib.sha256((task+'/'+family).encode()).hexdigest()[:6],16)
    title = family.upper()+' '+str(seed%97)
    value = {'text':repr('ALPHA' if side=='a' else 'OMEGA'),
             'color':repr('#2678b8' if side=='a' else '#c74838'),
             'position':str(0 if side=='a' else 1),
             'structure':repr('row' if side=='a' else 'column')}[attr]
    if task=='chart':
        draw = {
         'vbars':"ax.bar(x,y,color='#888888')", 'hbars':"ax.barh(x,y,color='#888888')",
         'line':"ax.plot(x,y,'o-',color='#888888')", 'area':"ax.fill_between(x,y,color='#888888')",
         'step':"ax.step(x,y,color='#888888')", 'scatter':"ax.scatter(x,y,color='#888888',s=40)",
         'errorbar':"ax.errorbar(x,y,yerr=.5,color='#888888')",
         'lollipop':"ax.vlines(x,0,y,color='#888888');ax.scatter(x,y,color='#555555')",
         'stem':"ax.stem(x,y)", 'stairs':"ax.stairs(y,[0,1,2,3,4])",
         'pie':"ax.pie(y,colors=['#555','#888','#aaa','#ccc'])",
         'heatmap':"ax.imshow([[1,2],[3,4]],cmap='Greys')",
         'box':"ax.boxplot([[1,2,3,4],[2,4,5,6]])",
         'violin':"ax.violinplot([[1,2,3,4],[2,4,5,6]])",
         'stack':"ax.stackplot(x,y,[v/2 for v in y],colors=['#888','#bbb'])",
         'bubble':"ax.scatter(x,y,s=[20,80,150,230],color='#888888')"}[family]
        pre=f'''import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
TARGET = {value}
SCALE = {scale:.6f}
fig = plt.figure(figsize=(8,5),dpi=100,facecolor='white')
fig.text(.04,.93,{title!r},fontsize=17)
fig.text(.04,.07,'Report 2026 - source panel',fontsize=12)
ax = fig.add_axes([.80,.24,.17,.55])
x=[1,2,3,4];y={[2+seed%3,5,3,6]!r}
{draw}
ax.set_title('Context',fontsize=10)
cx,cy=310,260
'''
        if attr=='text':
            body="fig.text(cx/800,cy/500,TARGET,ha='center',va='center',fontfamily='DejaVu Sans Mono',fontsize=22*SCALE*72/100,color='#111111')\n"
        else:
            if attr=='color': body="boxes=[(cx-30*SCALE,cy-22*SCALE,60*SCALE,44*SCALE)]\ncolor=TARGET\n"
            elif attr=='position': body="boxes=[(cx+(-48 if TARGET==0 else 16)*SCALE,cy-16*SCALE,32*SCALE,32*SCALE)]\ncolor='#2678b8'\n"
            else: body="boxes=([(cx-45*SCALE,cy-15*SCALE,36*SCALE,30*SCALE),(cx+9*SCALE,cy-15*SCALE,36*SCALE,30*SCALE)] if TARGET=='row' else [(cx-15*SCALE,cy-45*SCALE,30*SCALE,36*SCALE),(cx-15*SCALE,cy+9*SCALE,30*SCALE,36*SCALE)])\ncolor='#2678b8'\n"
            body+="for left,bottom,width,height in boxes:\n    fig.add_artist(Rectangle((left/800,bottom/500),width/800,height/500,transform=fig.transFigure,facecolor=color,edgecolor='none'))\n"
        code=pre+body+'plt.show()\n'
    else:
        contents={
         'catalog':'<b>Collection</b><p>Books</p><p>Prints</p>',
         'sidebar':'<nav>Overview<hr>Archive<hr>Settings</nav>',
         'article':'<article><b>Field notes</b><p>Quiet spaces</p><em>Read story</em></article>',
         'timeline':'<ol><li>Planning</li><li>Design</li><li>Launch</li></ol>',
         'dashboard':'<b>Visitors</b><h2>314</h2><small>This week</small>',
         'table':'<table><tr><th>Item</th><th>Count</th></tr><tr><td>Pens</td><td>12</td></tr></table>',
         'profile':'<div style="border-radius:50%;background:#ddd;width:50px;height:50px">JD</div><p>Designer</p>',
         'pricing':'<b>Studio</b><h2>$29</h2><button>Subscribe</button>',
         'faq':'<details open><summary>Shipping?</summary><p>Two days</p></details>',
         'form':'<label>Name<input value="Jane"></label><button>Save</button>',
         'kanban':'<div style="border-left:5px solid #999">Todo<br>Sketch</div><hr>Done<br>Review',
         'hero':'<h2>Hello.</h2><p>Build better</p><button>Start</button>',
         'calendar':'<table><tr><th>Mon</th><th>Tue</th></tr><tr><td>12</td><td>13</td></tr></table>',
         'invoice':'<b>Invoice 204</b><hr>Subtotal $40<hr>Total $42',
         'search':'<input value="Find projects"><ul><li>Studio</li><li>Garden</li></ul>',
         'gallery':'<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px"><i style="background:#999;height:40px"></i><i style="background:#ccc"></i><i style="background:#bbb;height:40px"></i></div>'}[family]
        if attr=='text':
            target=f'<div class="target" style="left:310px;top:240px;transform:translate(-50%,-50%);font:{22*scale:.6f}px monospace;color:#111;white-space:nowrap">'+('__TARGET__')+'</div>'
            style=''
        else:
            if attr=='color':
                target='<div class="target" style="'+f'left:{310-30*scale:.6f}px;top:{240-22*scale:.6f}px;width:{60*scale:.6f}px;height:{44*scale:.6f}px;background:__TARGET__'+'"></div>'
                style=''
            elif attr=='position':
                target='<div class="target" style="'+f'left:calc(310px + (__TARGET__ * 64 - 48) * {scale:.6f}px);top:{240-16*scale:.6f}px;width:{32*scale:.6f}px;height:{32*scale:.6f}px;background:#2678b8'+'"></div>'
                style=''
            else:
                target='<div class="target pattern __TARGET__"><i></i><i></i></div>'
                style=f'.pattern {{left:{310-45*scale:.6f}px;top:{240-45*scale:.6f}px;width:{90*scale:.6f}px;height:{90*scale:.6f}px;display:flex;align-items:center;justify-content:center;gap:{18*scale:.6f}px}} .pattern.row {{flex-direction:row}} .pattern.column {{flex-direction:column}} .pattern i {{display:block;background:#2678b8;flex:none;width:{30*scale:.6f}px;height:{30*scale:.6f}px}}'
        # Only this literal differs between the two references.
        literal=value.strip("'")
        code=f'''<!doctype html><html><head><meta charset="utf-8"><style>
* {{box-sizing:border-box}} body {{margin:0;background:white;color:#222;font:16px Arial}}
header {{position:absolute;left:32px;top:20px;font-size:24px}}
aside {{position:absolute;left:640px;top:120px;width:136px;min-height:220px;padding:10px;border:1px solid #aaa}}
footer {{position:absolute;left:32px;top:450px}} input {{max-width:110px}} .target {{position:absolute}}
{style}</style></head><body><header>{title}</header><aside>{contents}</aside>
{target.replace('__TARGET__',literal)}<footer>Report 2026 - source panel</footer></body></html>'''
        marker=target.split('__TARGET__')[0]
        start=code.index(marker)+len(marker)
        return code,[start,start+len(literal)]
    start=code.index('TARGET = ')+len('TARGET = ')
    return code,[start,start+len(value)]


class ReferenceRenderer:
    def __init__(self,task):
        self.task=task
        if task=='web':
            from playwright.sync_api import sync_playwright
            self.p=sync_playwright().start()
            self.browser=self.p.chromium.launch(headless=True,args=['--disable-gpu','--no-sandbox'])
            self.page=self.browser.new_page(viewport={'width':800,'height':500},device_scale_factor=1)
            self.page.route('**/*',lambda r:r.abort() if r.request.url.startswith(('http:','https:')) else r.continue_())
        else:
            import matplotlib
            matplotlib.use('Agg')

    def close(self):
        if self.task=='web': self.browser.close();self.p.stop()

    def render(self,code,path):
        texts=[]
        if self.task=='chart':
            import matplotlib.pyplot as plt
            from matplotlib.text import Text
            original=plt.show;plt.show=lambda:None
            try:
                exec(compile(code,'controlled_vfl_reference','exec'),{'__name__':'__main__'})
                fig=plt.gcf();fig.canvas.draw();rr=fig.canvas.get_renderer()
                for t in fig.findobj(Text):
                    if t.get_visible() and t.get_text().strip():
                        b=t.get_window_extent(rr)
                        if b.x1>0 and b.x0<800 and b.y1>0 and b.y0<500:
                            texts.append(dict(text=t.get_text(),bbox=[b.x0/800,(500-b.y1)/500,b.x1/800,(500-b.y0)/500]))
                fig.savefig(path,dpi=100)
            finally: plt.show=original;plt.close('all')
        else:
            self.page.set_content(code,wait_until='load',timeout=20000)
            self.page.evaluate('document.fonts.ready')
            texts=self.page.evaluate('''() => {let a=[],w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT),n;
              while(n=w.nextNode()){if(!n.textContent.trim()||['STYLE','SCRIPT'].includes(n.parentElement.tagName))continue;
              let r=document.createRange();r.selectNodeContents(n);let b=r.getBoundingClientRect();if(b.width&&b.height&&b.right>0&&b.left<800&&b.bottom>0&&b.top<500)a.push({text:n.textContent.trim(),bbox:[b.left/800,b.top/500,b.right/800,b.bottom/500]});}return a;}''')
            self.page.screenshot(path=str(path),animations='disabled')
        atomic_json(path.with_suffix('.render.json'),dict(state='rendered',texts=texts))
        return np.asarray(Image.open(path).convert('RGB'))


def changed(a,b): return np.max(np.abs(a.astype(int)-b.astype(int)),axis=-1)>8


def calibrate(renderer,task,family,attr,size,folder,initial_scale=1.):
    target=SIZES[size];scale=initial_scale;trials=[]
    for attempt in range(12):
        arrays=[];sides={}
        for side in ['a','b']:
            code,span=source(task,family,attr,side,scale)
            src=folder/(side+('.py' if task=='chart' else '.html'));src.write_text(code)
            image=folder/(side+'.png');arrays.append(renderer.render(code,image))
            sides[side]=dict(code=str(src),image=str(image),attribute_span=span,
                             code_sha256=sha(src),image_sha256=sha(image))
        mask=changed(*arrays);fraction=float(mask.mean())
        trials.append(dict(scale=scale,fraction=fraction))
        if abs(fraction/target-1)<=CALIPER: break
        assert fraction>0, ('invisible perturbation',task,family,attr,size)
        scale*=np.sqrt(target/fraction)
    else: raise ValueError(('area calibration did not converge',task,family,attr,size,trials))
    ys,xs=np.where(mask);bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    assert 8<=bbox[0] and bbox[2]<=620 and 60<=bbox[1] and bbox[3]<=440,('perturbation outside reserved panel',bbox)
    maskpath=folder/'changed_pixels.png';Image.fromarray(mask.astype('uint8')*255).save(maskpath)
    resized=[np.asarray(Image.fromarray(a).resize((448,280))) for a in arrays]
    a,b=[Path(sides[s]['code']).read_text() for s in ['a','b']]
    sa,sb=[sides[s]['attribute_span'] for s in ['a','b']]
    assert a[:sa[0]]==b[:sb[0]] and a[sa[1]:]==b[sb[1]:], 'Non-target source changed'
    return dict(**sides,changed_mask=str(maskpath),change_fraction=fraction,target_fraction=target,
        changed_bbox=bbox,bbox_fraction=(bbox[2]-bbox[0])*(bbox[3]-bbox[1])/400000,
        changed_fraction_448=float(changed(*resized).mean()),
        mean_rgb_severity=float(np.abs(arrays[0].astype(float)-arrays[1])[mask].mean()/255),
        calibration=trials)


def prepare(task,limit=None):
    guard();budget();os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH','/home/xzy/.cache/ms-playwright')
    renderer=ReferenceRenderer(task);pairs=[];scales={}
    try:
        ordered=sorted(FAMILIES[task],key=lambda f:split_of(task,f)!='dev')
        families=ordered if limit is None else ordered[:limit]
        for family in families:
            for size in SIZES:
                for attr in ATTRS:
                    budget();key=f'{task}_{family}_{size}_{attr}';folder=ROOT/'pairs'/key;folder.mkdir(parents=True,exist_ok=True)
                    record=folder/'pair.json'
                    if record.exists():
                        pair=read(record)
                        for s in ['a','b']:
                            assert sha(pair[s]['image'])==pair[s]['image_sha256'] and sha(pair[s]['code'])==pair[s]['code_sha256']
                    else:
                        pair=dict(id=key,task=task,attribute=attr,size=size,template_family=task+'/'+family,
                            scene_family=task+'/'+family,split=split_of(task,family),source='controlled_synthetic_size_v1',
                            **calibrate(renderer,task,family,attr,size,folder,scales.get((attr,size),1.)))
                        atomic_json(record,pair)
                    scales[attr,size]=pair['calibration'][-1]['scale']
                    pairs.append(pair)
                    atomic_json(ROOT/f'progress/prepare_{task}.json',dict(state='running',pairs=len(pairs),last=key,timestamp=time.time()))
                    print('prepared',key,pair['change_fraction'],flush=True)
    finally:renderer.close()
    atomic_json(ROOT/(f'{task}_complete.json' if limit is None else f'{task}_pilot_assets.json'),dict(state='completed',pairs=pairs))


def finalize():
    guard();pairs=sum([read(ROOT/f'{t}_complete.json')['pairs'] for t in FAMILIES],[])
    assert len(pairs)==384 and len({p['id'] for p in pairs})==384
    groups={s:{p['template_family'] for p in pairs if p['split']==s} for s in ['dev','test']}
    assert not groups['dev']&groups['test']
    hashes={s:{p[k]['image_sha256'] for p in pairs if p['split']==s for k in ['a','b']} for s in ['dev','test']}
    assert not hashes['dev']&hashes['test']
    for size,target in SIZES.items():
        fractions=[p['change_fraction'] for p in pairs if p['size']==size]
        assert all(abs(a/target-1)<=CALIPER for a in fractions)
    for split in ['dev','test']:
        selected=[p for p in pairs if p['split']==split];assert len(selected)==192
        assert set(Counter((p['task'],p['attribute'],p['size']) for p in selected).values())=={8}
        atomic_json(ROOT/f'{split}_manifest.json',dict(state='completed',split=split,pairs=selected))
    pilot=[]
    for task in FAMILIES:
        family=next(f for f in FAMILIES[task] if split_of(task,f)=='dev')
        pilot += [p for p in pairs if p['task']==task and p['template_family']==task+'/'+family]
    assert len(pilot)==24
    atomic_json(ROOT/'pilot_manifest.json',dict(state='completed',split='pilot',pairs=pilot))
    atomic_json(ROOT/'split_audit.json',dict(state='passed',pairs=384,dev=192,test=192,
        dev_test_template_overlap=0,dev_test_exact_image_overlap=0,
        areas={size:dict(target=target,min=min(p['change_fraction'] for p in pairs if p['size']==size),max=max(p['change_fraction'] for p in pairs if p['size']==size)) for size,target in SIZES.items()},
        manifests={s:sha(ROOT/f'{s}_manifest.json') for s in ['dev','test','pilot']}))
    contact_sheet(pilot)


def contact_sheet(pairs):
    from PIL import ImageDraw
    selected=[p for p in pairs if p['attribute'] in ['text','color']]
    sheet=Image.new('RGB',(800,len(selected)*175),'white');draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(selected):
        draw.text((5,i*175+3),f"{p['id']} actual changed area={p['change_fraction']:.3%}",fill='black')
        for j,s in enumerate(['a','b']):
            image=Image.open(p[s]['image']).convert('RGB');image.thumbnail((280,145));sheet.paste(image,(j*280,i*175+25))
        image=Image.open(p['changed_mask']).convert('RGB');image.thumbnail((224,140));sheet.paste(image,(565,i*175+25))
    sheet.save(ROOT/'area_examples.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['chart','web','finalize'],required=True);parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    finalize() if args.task=='finalize' else prepare(args.task,args.limit)
