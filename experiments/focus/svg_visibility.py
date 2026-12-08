"""Deterministic SVG pixel-contribution reference using CairoSVG."""
import copy
import io
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

DRAWABLE={'path','rect','circle','ellipse','line','polyline','polygon','text','tspan','image','use'}
NONPAINT={'defs','clipPath','mask','filter','pattern','symbol','metadata','style'}


def svg_visibility(code,width,height):
    import cairosvg
    from defusedxml.ElementTree import fromstring
    root=fromstring(code)
    if root.tag.split('}')[-1]!='svg':raise ValueError('Expected SVG root')
    if re.search(r'(?:href|url\()\s*[=\(]?\s*[\"\']?(?:https?:|file:)',code,re.I):
        raise ValueError('External SVG assets require a verified asset resolver')
    if any(n.tag.split('}')[-1]=='foreignObject' for n in root.iter()):
        raise ValueError('CairoSVG foreignObject unsupported; renderer support not verified')
    def render(suppress_use=None):
        source=ET.tostring(root)
        if suppress_use is None:
            raw=cairosvg.svg2png(bytestring=source,output_width=width,output_height=height,
                                background_color='white')
        else:
            # CairoSVG expands <use> before checking its own opacity/display.
            # Skip this exact instance at draw time, preserving XML, styles,
            # definitions and other instances of the same referenced shape.
            from cairosvg.parser import Tree
            from cairosvg.surface import PNGSurface
            tree=Tree(bytestring=source)
            target=list(tree.xml_tree.iter())[suppress_use]
            class InstanceSuppressedSurface(PNGSurface):
                def draw(self,node):
                    if node.tag=='use' and node.xml_tree is target:return
                    super().draw(node)
            output=io.BytesIO()
            surface=InstanceSuppressedSurface(tree,output,96,output_width=width,output_height=height,
                                              background_color='white')
            surface.finish();raw=output.getvalue()
        return np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
    base=render();relevance=np.zeros((height,width),dtype=np.float32);nodes=[]
    def walk(el,blocked=False):
        tag=el.tag.split('}')[-1]
        blocked=blocked or tag in NONPAINT
        if tag in DRAWABLE and not blocked:yield el
        for child in el:yield from walk(child,blocked)
    for index,el in enumerate(walk(root)):
        old=el.get('style')
        if el.tag.split('}')[-1]=='use':
            removed=render(suppress_use=list(root.iter()).index(el))
        else:
            el.set('style',(old or '')+';opacity:0!important')
            try:removed=render()
            finally:
                if old is None:del el.attrib['style']
                else:el.set('style',old)
        mask=np.any(np.abs(base.astype(np.int16)-removed.astype(np.int16))>1,axis=-1)
        yy,xx=np.nonzero(mask)
        bbox=None if not len(xx) else [int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
        nodes.append(dict(id=el.get('id') or f'svg-{index}',tag=el.tag.split('}')[-1],
                          text=''.join(el.itertext())[:160],bbox=bbox,visible=bool(mask.any()),
                          visible_pixels=int(mask.sum()),reason=None if mask.any() else 'no_final_pixel_contribution'))
        relevance=np.maximum(relevance,mask)
    if not np.array_equal(render(),base):raise ValueError('SVG rasterization changed after restoring XML')
    return base,relevance,nodes
