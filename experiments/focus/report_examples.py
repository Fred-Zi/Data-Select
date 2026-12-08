"""CPU-only publication of diagnostics; recompute focus after render completion."""
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from focus import layer_focus,project_area,target_area
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/examples')


def panel(image,title,size=(320,260)):
    canvas=Image.new('RGB',(size[0],size[1]+30),'white')
    image=image.copy().convert('RGB');image.thumbnail(size)
    canvas.paste(image,((size[0]-image.width)//2,30+(size[1]-image.height)//2))
    ImageDraw.Draw(canvas).text((8,8),title,fill='black')
    return canvas


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    cards=[];reports=[]
    for sample in manifest['examples']:
        directory=Path(sample['output'])
        source=Image.open(sample['input']).convert('RGB')
        status_path=directory/'render_status.json'
        render=json.loads(status_path.read_text()) if status_path.exists() else {'state':'pending_cpu'}
        results={'id':sample['id'],'render':render}
        boxes=source.copy()
        draw=ImageDraw.Draw(boxes)
        elements_path=directory/'elements.json'
        if elements_path.exists():
            for node in json.loads(elements_path.read_text()):
                b=node.get('bbox')
                if b and node['visible']:
                    draw.rectangle(b,outline='#00a070',width=2)
        panels=[panel(source,'Input'),panel(boxes,'Visible element boxes')]
        relevance_path=directory/'relevance.png'
        if relevance_path.exists():panels.append(panel(Image.open(relevance_path),'Visible relevance'))
        attention_path=directory/'attention.npz'
        if attention_path.exists():
            data=np.load(attention_path);attention=data['attention'];grid=tuple(data['grid'])
            for title,values in [('Attention: all 0-35',attention.mean(axis=0)),
                                 ('Attention: mid 12-24',attention[12:25].mean(axis=0))]:
                field=values.reshape(grid)
                # Quantization below is ONLY a display transformation.
                normalized=(field-field.min())/(field.max()-field.min()+1e-12)
                from matplotlib import colormaps
                colors=(colormaps['magma'](normalized)[...,:3]*255).astype('uint8')
                heat=Image.fromarray(colors).resize(source.size,Image.Resampling.NEAREST)
                panels.append(panel(heat,title))
            if render.get('alignment_verified') and relevance_path.exists():
                relevance=np.asarray(Image.open(relevance_path),dtype=float)/255
                target=target_area(relevance)
                if target is not None:
                    values=layer_focus(attention,project_area(np.ones_like(relevance),grid),project_area(target,grid))
                    if values is not None:
                        results.update(focus_all=float(values.mean()),focus_mid=float(values[12:25].mean()),layers=values.tolist())
                        extraction=directory/'focus_status.json'
                        if extraction.exists():
                            current=json.loads(extraction.read_text())
                            current.update(state='scored',focus_all=results['focus_all'],
                                           focus_mid=results['focus_mid'],layers=results['layers'],
                                           renderer=render['renderer'],mean_rgb_error=render['mean_rgb_error'])
                            current.pop('support',None)
                            atomic_json(extraction,current)
        while len(panels)<5:
            panels.append(panel(Image.new('RGB',(320,260),'#f0f0f0'),'Pending / unsupported'))
        sheet=Image.new('RGB',(320*5,290),'white')
        for index,p in enumerate(panels[:5]):sheet.paste(p,(index*320,0))
        sheet.save(directory/'diagnostic.jpg',quality=90)
        atomic_json(directory/'diagnostic.json',results)
        reports.append(results)
        detail=html.escape(json.dumps({k:v for k,v in results.items() if k!='layers'},ensure_ascii=False))
        cards.append(f'<article><h2>{html.escape(sample["id"])}</h2><img src="{sample["id"]}/diagnostic.jpg"><pre>{detail}</pre></article>')
    (ROOT/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Visible focus diagnostics</title>
      <style>body{font:15px system-ui;max-width:1650px;margin:30px auto;background:#fafafa}article{background:white;padding:20px;margin:18px 0}img{width:100%}pre{white-space:pre-wrap}</style>
      <h1>Visible focus: full-pool diagnostic samples</h1>
      <p>Diagnostic examples, not selection results. Green boxes show visible contribution. Scores require verified render alignment. Display normalization is excluded from scoring.</p>'''+''.join(cards))
    atomic_json('/storage/zjs/res/selection_v2/reports/example_diagnostics.json',dict(
        state='diagnostic_only',total=len(reports),aligned=sum(bool(r['render'].get('alignment_verified')) for r in reports),
        scored=sum('focus_mid' in r for r in reports),results=reports))


if __name__=='__main__':main()
