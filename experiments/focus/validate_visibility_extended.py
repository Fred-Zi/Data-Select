"""Independent analytic geometry for each production renderer; no real-data gate promotion."""
import json
from pathlib import Path
import numpy as np
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/visibility/extended_truth')


def main():
    from playwright.sync_api import sync_playwright
    from visibility import render_document,save_result
    from svg_visibility import svg_visibility
    from chart_visibility import figure_visibility
    reports=[]
    def check(engine,result,expected):
        base,rel,nodes=result[:3]
        save_result(OUT/engine,base,rel,nodes)
        for key,bbox in expected.items():
            matching=[n for n in nodes if key in (n['id'],n.get('original_id'),n.get('gid'))]
            assert len(matching)==1,(engine,key,matching)
            n=matching[0]
            if bbox is None:
                assert not n['visible'] and n['visible_pixels']==0,(engine,key,n)
            else:
                assert n['bbox']==bbox,(engine,key,n['bbox'],bbox)
                assert n['visible_pixels']==(bbox[2]-bbox[0])*(bbox[3]-bbox[1]),(engine,key,n)
            reports.append(dict(engine=engine,id=key,expected_bbox=bbox,actual_bbox=n['bbox'],pixels=n['visible_pixels'],passed=True))
    doc='''<!doctype html><style>html,body{margin:0;background:white}div{position:absolute}
    .pseudo::before{content:'';position:absolute;width:20px;height:20px;background:red}
    .shadow{width:10px;height:10px;box-shadow:10px 0 0 red}
    </style><div id="pseudo" class="pseudo" style="left:10px;top:10px"></div>
    <div id="shadow" class="shadow" style="left:80px;top:60px"></div>
    <div id="hidden" class="pseudo" style="left:40px;top:10px;opacity:0"></div>
    <div id="outside" class="pseudo" style="left:180px;top:10px"></div>
    <div style="left:110px;top:10px;width:20px;height:20px;overflow:hidden">
      <div id="clipped" style="left:10px;top:0;width:30px;height:20px;background:blue"></div></div>'''
    with sync_playwright() as p:
        browser=p.chromium.launch(args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage'])
        try:check('html',render_document(browser,doc,160,96),dict(pseudo=[10,10,30,30],shadow=[90,60,100,70],hidden=None,outside=None,clipped=[120,10,130,30]))
        finally:browser.close()
    svg='''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="160" height="96" viewBox="10 20 160 96">
    <defs><clipPath id="cp"><rect x="20" y="30" width="20" height="20"/></clipPath>
      <rect id="template" x="0" y="0" width="10" height="10" fill="blue"/></defs>
    <rect id="clipped" x="20" y="30" width="50" height="30" fill="blue" clip-path="url(#cp)"/>
    <g transform="translate(80 40) rotate(90)"><rect id="rotated" width="20" height="10" fill="red"/></g>
    <g opacity="0"><rect id="hidden" width="60" height="60" fill="green"/></g>
    <rect id="occluded" x="110" y="30" width="20" height="20" fill="red"/>
    <rect x="110" y="30" width="20" height="20" fill="green"/>
    <use id="instance" xlink:href="#template" x="140" y="80"/>
    <use id="other-instance" xlink:href="#template" x="140" y="100"/>
    </svg>'''
    check('cairosvg',svg_visibility(svg,160,96),dict(clipped=[10,10,30,30],rotated=[60,20,70,40],hidden=None,occluded=None,instance=[130,60,140,70],**{'other-instance':[130,80,140,90]}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import IdentityTransform,Bbox
    fig=plt.figure(figsize=(1.6,.96),dpi=100)
    def rect(gid,xy,w,h,color,**kwargs):
        patch=Rectangle(xy,w,h,transform=IdentityTransform(),facecolor=color,edgecolor='none',antialiased=False,gid=gid,**kwargs)
        fig.add_artist(patch);return patch
    clipped=rect('clipped',(20,26),40,30,'blue',clip_on=True)
    clipped.set_clip_box(Bbox.from_extents(20,26,40,56))
    rect('hidden',(50,66),20,20,'red',visible=False)
    rect('occluded',(80,66),20,20,'red')
    rect('top',(80,66),20,20,'green',zorder=5)
    rect('outside',(180,26),20,20,'red')
    try:check('matplotlib',figure_visibility(fig),dict(clipped=[20,40,40,70],hidden=None,occluded=None,top=[80,10,100,30],outside=None))
    finally:plt.close('all')
    atomic_json('/storage/zjs/res/selection_v2/reports/extended_visibility_truth.json',dict(state='passed',tests=reports,
        independent_geometry=True,real_human_annotation=False,quality_gate_promoted=False))
    print(json.dumps(reports),flush=True)


if __name__=='__main__':main()
