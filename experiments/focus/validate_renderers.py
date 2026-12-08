"""Additional analytic truth checks for deterministic SVG and matplotlib."""
import numpy as np
from svg_visibility import svg_visibility
from runtime import atomic_json


def main():
    svg='''<svg xmlns="http://www.w3.org/2000/svg" width="160" height="96" viewBox="10 20 160 96">
      <defs><clipPath id="clip"><rect x="20" y="30" width="20" height="20"/></clipPath></defs>
      <rect id="clipped" x="20" y="30" width="50" height="30" fill="blue" clip-path="url(#clip)"/>
      <g transform="translate(80 40) rotate(90)"><rect id="rotated" width="20" height="10" fill="red"/></g>
      <g opacity="0"><rect id="hidden" width="60" height="60" fill="green"/></g>
      <rect id="covered" x="110" y="30" width="20" height="20" fill="red"/>
      <rect x="110" y="30" width="20" height="20" fill="green"/>
      </svg>'''
    _,_,nodes=svg_visibility(svg,160,96)
    by_id={n['id']:n for n in nodes}
    assert by_id['clipped']['visible_pixels']==400
    assert by_id['rotated']['visible_pixels']==200
    assert by_id['hidden']['visible_pixels']==by_id['covered']['visible_pixels']==0
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from chart_visibility import figure_visibility
    fig=plt.figure(figsize=(2,1.2),dpi=80)
    ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    specifications=[('hidden',(.1,.1),.2,.2,'red',False,1.),
                    ('alpha_zero',(.1,.1),.2,.2,'red',True,0.),
                    ('covered',(.1,.1),.2,.2,'red',True,1.),
                    ('cover',(.1,.1),.2,.2,'green',True,1.),
                    ('clipped',(.75,.25),.5,.5,'blue',True,1.)]
    for gid,xy,w,h,color,visible,alpha in specifications:
        p=Rectangle(xy,w,h,facecolor=color,edgecolor='none',antialiased=False,
                    visible=visible,alpha=alpha,gid=gid);ax.add_patch(p)
    _,_,nodes2=figure_visibility(fig)
    by_gid={n['gid']:n for n in nodes2 if n.get('gid')}
    for gid in ('hidden','alpha_zero','covered'):assert by_gid[gid]['visible_pixels']==0
    assert by_gid['clipped']['visible_pixels']==40*48,by_gid['clipped']
    plt.close('all')
    atomic_json('/storage/zjs/res/selection_v2/reports/renderer_validation.json',dict(state='passed',svg=nodes,chart=list(by_gid.values())))
    print('SVG and chart clipping/visibility/occlusion analytic truth passed',flush=True)


if __name__=='__main__':main()
