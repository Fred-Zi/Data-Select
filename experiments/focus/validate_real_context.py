"""Analytic sentinel geometry in unchanged copies of real documents.

These are controlled interventions, not independent annotations of original
objects, and cannot pass the real-human-IoU gate.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from runtime import atomic_json
from svg_visibility import svg_visibility
from visibility import render_document,save_result

ROOT=Path('/storage/zjs/res/selection_v2')
NS='http://www.w3.org/2000/svg'
PREFIX='selection-v2-independent-probe-'


def main():
    audit=ROOT/'visibility/full_pool_audit_200_v3'
    manifest=json.loads((audit/'manifest.json').read_text())['examples']
    selected=[]
    for sample in sorted(manifest,key=lambda s:s['id']):
        directory=Path(sample['output']);status=json.loads((directory/'render_status.json').read_text())
        if not status.get('alignment_verified'):continue
        ref=json.loads((directory/'reference.json').read_text())
        if ref['task']=='svg' or (ref['task']=='web' and sample['id'] in ['041-vinci-web','047-vinci-web','048-vinci-web','062-vinci-web']):
            selected.append((sample,ref))
    reports=[]
    def validate(sample,base,rel,nodes,expected):
        checks=[]
        for suffix,bbox in expected.items():
            key=PREFIX+suffix
            found=[n for n in nodes if key in (n.get('id'),n.get('original_id'))]
            assert len(found)==1,(sample['id'],suffix,len(found))
            n=found[0]
            assert n['bbox']==bbox,(sample['id'],suffix,n['bbox'],bbox)
            pixels=0 if bbox is None else (bbox[2]-bbox[0])*(bbox[3]-bbox[1])
            assert n['visible_pixels']==pixels,(sample['id'],suffix,n['visible_pixels'],pixels)
            checks.append(dict(id=key,bbox=bbox,pixels=pixels,passed=True))
        out=ROOT/'visibility/real_context_truth'/sample['id']
        save_result(out,base,rel,[n for n in nodes if (n.get('original_id') or n['id']).startswith(PREFIX)])
        reports.append(dict(id=sample['id'],source_task=sample.get('source_task',sample['task']),checks=checks))
        atomic_json(ROOT/'reports/real_context_truth.json',dict(state='running',completed=len(reports),total=len(selected),results=reports))
        print(sample['id'],'passed',len(checks),flush=True)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage'])
        try:
            for sample,ref in selected:
                w,h=sample['width'],sample['height']
                if ref['task']=='svg':
                    root=ET.fromstring(ref['code'])
                    assert PREFIX not in ref['code']
                    root.set('width',str(w));root.set('height',str(h))
                    outer=ET.Element('{'+NS+'}svg',{'width':str(w),'height':str(h),'viewBox':f'0 0 {w} {h}'})
                    outer.append(root)
                    original=np.asarray(Image.open(Path(sample['output'])/'render.png').convert('RGB'))
                    colors=set(map(tuple,np.unique(original.reshape(-1,3),axis=0)))
                    color=next(f'rgb({r},253,127)' for r in range(1,255) if (r,253,127) not in colors)
                    def rect(parent,suffix,x,y,width,height,**attrs):
                        a=dict(id=PREFIX+suffix,x=str(x),y=str(y),width=str(width),height=str(height),fill=color)
                        a.update(attrs);return ET.SubElement(parent,'{'+NS+'}rect',a)
                    hidden=ET.SubElement(outer,'{'+NS+'}g',{'opacity':'0'});rect(hidden,'hidden',0,0,20,20)
                    rect(outer,'outside',w+10,10,20,20)
                    rect(outer,'partial',10,10,30,20);rect(outer,'cover',20,10,20,20,fill='rgb(255,1,128)')
                    defs=ET.SubElement(outer,'{'+NS+'}defs')
                    cp=ET.SubElement(defs,'{'+NS+'}clipPath',{'id':PREFIX+'clip'})
                    rect(cp,'clip-shape',50,40,10,20)
                    rect(outer,'clipped',50,40,30,20,**{'clip-path':'url(#'+PREFIX+'clip)'})
                    rect(defs,'template',0,0,10,10)
                    for suffix,x in [('instance',80),('other-instance',100)]:
                        ET.SubElement(outer,'{'+NS+'}use',{'id':PREFIX+suffix,'{http://www.w3.org/1999/xlink}href':'#'+PREFIX+'template','x':str(x),'y':'10'})
                    base,rel,nodes=svg_visibility(ET.tostring(outer,encoding='unicode'),w,h)
                    validate(sample,base,rel,nodes,dict(hidden=None,outside=None,partial=[10,10,20,30],cover=[20,10,40,30],clipped=[50,40,60,60],instance=[80,10,90,20],**{'other-instance':[100,10,110,20]}))
                else:
                    reset='all:initial!important;display:block!important;position:absolute!important;'
                    probes=f'''<style>#{PREFIX}pseudo::before{{content:''!important;position:absolute!important;width:20px!important;height:20px!important;background:rgb(1,253,127)!important;}}</style>
                    <div style="{reset}position:fixed!important;left:0!important;top:0!important;width:160px!important;height:96px!important;z-index:2147483647!important;isolation:isolate!important;">
                    <div id="{PREFIX}pseudo" style="{reset}left:10px!important;top:10px!important;"></div>
                    <div id="{PREFIX}shadow" style="{reset}left:80px!important;top:60px!important;width:10px!important;height:10px!important;box-shadow:10px 0 0 rgb(1,253,127)!important;"></div>
                    <div id="{PREFIX}hidden" style="{reset}left:40px!important;top:10px!important;width:20px!important;height:20px!important;background:red!important;opacity:0!important;"></div>
                    <div style="{reset}left:110px!important;top:10px!important;width:20px!important;height:20px!important;overflow:hidden!important;">
                    <div id="{PREFIX}clipped" style="{reset}left:10px!important;top:0!important;width:30px!important;height:20px!important;background:rgb(1,253,127)!important;"></div></div></div>'''
                    code=re.sub(r'</body\s*>',lambda m:probes+m.group(0),ref['code'],count=1,flags=re.I)
                    if code==ref['code']:code+=probes
                    base,rel,nodes,_=render_document(browser,code,w,h,asset_receipts=[])
                    validate(sample,base,rel,nodes,dict(pseudo=[10,10,30,30],shadow=[90,60,100,70],hidden=None,clipped=[120,10,130,30]))
        finally:browser.close()
    atomic_json(ROOT/'reports/real_context_truth.json',dict(state='passed',documents=len(reports),
        tests=sum(len(x['checks']) for x in reports),results=reports,source_code_modified=False,
        controlled_interventions_only=True,original_real_objects_independently_annotated=False,quality_gate_promoted=False))


if __name__=='__main__':main()
