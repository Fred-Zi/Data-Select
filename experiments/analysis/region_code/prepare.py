from pathlib import Path
import json,os,hashlib
os.environ['MPLBACKEND']='Agg'
from PIL import Image
import numpy as np
from playwright.sync_api import sync_playwright
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
COL=['#2574ad','#d36c32']
cases=[]
for kind,labels in [('web',['Save','Cancel']),('chart',['North','South'])]:
 for flip in [0,1]:
  name=f'{kind}-{flip+1}'; base=D/name;base.mkdir(exist_ok=True)
  positions=[(1 if flip else 0),(0 if flip else 1)]
  if kind=='web':
   source='<style>body{margin:0;background:white}button{position:absolute;top:142px;width:160px;height:64px;color:white;border:none;border-radius:0;font:24px Arial;}\n'
   for i,l in enumerate(labels):
    source+=f'#{l.lower()} {{ left: {88+304*positions[i]}px; background: {COL[i]}; }}\n'
   source+='</style>\n'+''.join(f'<button id="{l.lower()}">{l}</button>\n' for l in labels)
   (base/'gold.html').write_text(source)
   with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/home/xzy/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell',args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':640,'height':360},device_scale_factor=1)
    page.set_content(source);page.screenshot(path=str(base/'input.png'))
    browser.close()
   prompt='Reproduce the screenshot as HTML and CSS. Give each button an id equal to its lowercase visible text. Use a separate CSS rule for each id. Return only the stylesheet in a style tag and the two button elements.'
  else:
   source='import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)\nfig.subplots_adjust(left=.10, right=.90, top=.90, bottom=.18)\n'
   for i,l in enumerate(labels):
    source+=f'ax.bar("{l}", 6, width=0.56, color="{COL[i]}")\n' if not flip else ''
   if flip:
    for i in (1,0):source+=f'ax.bar("{labels[i]}", 6, width=0.56, color="{COL[i]}")\n'
   source+='ax.set_xlim(-0.5, 1.5)\nax.set_ylim(0, 8)\nplt.show()\n'
   (base/'gold.py').write_text(source)
   # Render only this fixed, locally authored reference. Never execute model output.
   ns={'out':str(base/'input.png')};exec(source.replace('plt.show()','fig.savefig(out)'),ns);plt.close(ns['fig'])
   prompt='Recreate this chart in Matplotlib. Use one ax.bar call per category, passing its visible category name as the first argument. Return only Python code.'
  pix=np.asarray(Image.open(base/'input.png').convert('RGB'))
  masks=[]
  for i,l in enumerate(labels):
   rgb=tuple(bytes.fromhex(COL[i][1:]));y,x=np.where(np.all(pix==rgb,axis=2))
   assert len(x)>3000
   x0,x1,y0,y1=int(x.min()),int(x.max()+1),int(y.min()),int(y.max()+1)
   mask=np.zeros(pix.shape[:2],np.uint8);mask[y0:y1,x0:x1]=255
   Image.fromarray(mask).save(base/(l+'.png'));masks.append([x0,y0,x1,y1])
  assert abs(np.prod(np.subtract(masks[0][2:],masks[0][:2]))/np.prod(np.subtract(masks[1][2:],masks[1][:2]))-1)<.04
  cases.append(dict(id=name,kind=kind,labels=labels,prompt=prompt,source=source,boxes=masks,width=pix.shape[1],height=pix.shape[0],image_sha=hashlib.sha256((base/'input.png').read_bytes()).hexdigest()))
(D/'cases.json').write_text(json.dumps(cases,indent=2))
