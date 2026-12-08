"""Reference visibility by retained-layout pixel contribution, HTML/SVG.

Slow audit renderer, not a claimed million-row production implementation.
Removing an element's paint (opacity=0 !important) retains its layout. Changed
pixels measure its final visible contribution after clipping and occlusion.
Scripted/animated/external-asset documents must pass a separate contract audit;
this deterministic reference renderer blocks document scripts with CSP.
"""
import io
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

SKIP = {'html', 'head', 'body', 'script', 'style', 'meta', 'link', 'title', 'desc',
        'defs', 'clippath', 'mask', 'filter', 'lineargradient', 'radialgradient',
        'stop', 'pattern', 'symbol'}


def png_array(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))


def screenshot(page):
    # Chromium occasionally rejects a compositor frame immediately after a
    # style update. Retry the SAME DOM/viewport; do not replace it with a blank.
    for attempt in range(3):
        try:return png_array(page.screenshot(full_page=False,animations='disabled',timeout=10000))
        except Exception as exc:
            if 'Page.captureScreenshot' not in str(exc) or attempt==2:raise
            page.evaluate('() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))')


def raster_stability(before, after):
    """Bound subpixel raster jitter; never accept layout/content drift."""
    delta = np.abs(before.astype(np.int16)-after.astype(np.int16))
    changed = np.any(delta > 2, axis=-1)
    report = dict(max_channel_delta=int(delta.max()), mean_channel_delta=float(delta.mean()),
                  changed_fraction=float(changed.mean()))
    report['stable'] = bool(report['max_channel_delta'] <= 16 and
                            report['mean_channel_delta'] <= .002 and
                            report['changed_fraction'] <= 1e-4)
    return report


def contribution(page, baseline_accept=None):
    page.add_style_tag(content='*,*::before,*::after {animation:none!important; transition:none!important; caret-color:transparent!important}')
    # Bound font readiness instead of waiting indefinitely on malformed pages.
    page.evaluate('() => Promise.race([document.fonts.ready, new Promise(resolve => setTimeout(resolve, 2000))])')
    # Native lazy images can start decoding after the document load event.
    # Settle only declared images intersecting this viewport before the first
    # alignment screenshot; late asset paint invalidates every difference mask.
    page.evaluate('''async () => {
      const visible=Array.from(document.images).filter(img=>{
        const r=img.getBoundingClientRect();
        return r.width>0&&r.height>0&&r.right>0&&r.bottom>0&&r.left<innerWidth&&r.top<innerHeight;
      });
      visible.forEach(img=>{if(img.loading==='lazy')img.loading='eager';});
      await Promise.all(visible.map(img=>Promise.race([
        img.decode().catch(()=>{}),new Promise(resolve=>setTimeout(resolve,2000))])));
    }''')
    # Fixed coordinates and viewport; never switch to scrollHeight/full_page.
    nodes = page.evaluate('''(skip) => {
      const S=new Set(skip); const out=[];
      for(const [i,el] of Array.from(document.querySelectorAll('*')).entries()) {
        const tag=el.tagName.toLowerCase();
        if(S.has(tag)||el.closest('defs,clipPath,mask,filter,pattern,symbol')) continue;
        const r=el.getBoundingClientRect(), s=getComputedStyle(el);
        const id='sv2-'+i; el.setAttribute('data-selection-v2-id',id);
        let reason=null;
        for(let p=el;p;p=p.parentElement){ const ps=getComputedStyle(p);
          if(ps.display==='none') {reason='display_none';break;}
          if(parseFloat(ps.opacity)===0) {reason='ancestor_opacity_zero';break;}
        }
        if(s.visibility==='hidden'||s.visibility==='collapse') reason='visibility_hidden';
        if(r.right<=0||r.bottom<=0||r.left>=innerWidth||r.top>=innerHeight) reason=reason||'outside_viewport';
        const text=Array.from(el.childNodes).filter(n=>n.nodeType===3).map(n=>n.textContent).join('').trim();
        const svg=el.namespaceURI==='http://www.w3.org/2000/svg';
        const pseudoPaint=['::before','::after'].some(p=>{
          const ps=getComputedStyle(el,p);
          return !['none','normal'].includes(ps.content)&&ps.display!=='none'&&ps.visibility!=='hidden'&&parseFloat(ps.opacity)!==0;
        });
        const paint=(svg&&['path','rect','circle','ellipse','line','polyline','polygon','text','image','use','foreignobject'].includes(tag))||
           Boolean(text)||['img','canvas','video','input','button','select','textarea'].includes(tag)||
           s.backgroundImage!=='none'||(!svg&&s.backgroundColor!=='rgba(0, 0, 0, 0)')||
           pseudoPaint||s.boxShadow!=='none'||s.textShadow!=='none'||parseFloat(s.outlineWidth)>0||
           [s.borderTopWidth,s.borderRightWidth,s.borderBottomWidth,s.borderLeftWidth].some(x=>parseFloat(x)>0);
        if(!paint&&!el.id) continue;
        out.push({id, original_id:el.id,tag,text:text.slice(0,160),
          bbox:[r.left,r.top,r.right,r.bottom],reason,paint});
      }
      return out;
    }''', sorted(SKIP))
    # Attribute insertion can invalidate SVG raster caches. Capture the
    # baseline only after the stable element identifiers are installed.
    baseline = screenshot(page)
    relevance = np.zeros(baseline.shape[:2], dtype=np.float32)
    if baseline_accept is not None and not baseline_accept(baseline):
        for node in nodes:
            node.update(layout_bbox=node['bbox'],bbox=None,visible=False,visible_pixels=0,
                        reason='visibility_not_evaluated_input_contract')
        return baseline,relevance,nodes,{}
    masks = {}
    node_masks = {}
    for node in nodes:
        mask = np.zeros(baseline.shape[:2], dtype=bool)
        if node['reason'] is None:
            locator = page.locator('[data-selection-v2-id="' + node['id'] + '"]')
            # visibility retains the original stacking/compositing context;
            # opacity=0 can change antialiasing after layer promotion in Chromium.
            old = locator.evaluate('''el => {
                const nodes=[el,...el.querySelectorAll('*')];
                const styles=nodes.map(n=>n.getAttribute('style'));
                nodes.forEach(n=>n.style.setProperty('visibility','hidden','important'));
                return styles;
            }''')
            removed = screenshot(page)
            locator.evaluate('''(el,styles) => [el,...el.querySelectorAll('*')].forEach((n,i)=>
                styles[i]===null?n.removeAttribute('style'):n.setAttribute('style',styles[i]))''', old)
            mask = np.any(np.abs(baseline.astype(np.int16)-removed.astype(np.int16)) > 1, axis=-1)
            if not mask.any():
                node['reason'] = 'no_final_pixel_contribution'
        node['visible_pixels'] = int(mask.sum())
        node['visible'] = bool(mask.any())
        masks[node['original_id'] or node['id']] = mask
        node_masks[node['id']] = mask
        if node['paint']:
            relevance = np.maximum(relevance, mask.astype(np.float32))
    after = screenshot(page)
    stability = raster_stability(baseline, after)
    if not stability['stable']:
        exc=ValueError('Non-deterministic rendering; visibility result invalid')
        exc.before=baseline
        exc.after=after
        raise exc
    # A <=16/255 variation in <=0.01% of pixels is raster noise, not evidence
    # of visible paint. Remove those locations from the aggregate relevance.
    noise = np.any(after != baseline, axis=-1)
    relevance[noise] = 0
    for mask in node_masks.values():
        mask[noise] = False
    for node in nodes:
        # Source HTML may contain duplicate IDs. Their internal masks must
        # never alias, particularly when only one of the duplicates is hidden.
        mask = node_masks[node['id']]
        node['layout_bbox'] = node['bbox']
        yy,xx=np.nonzero(mask)
        node['bbox'] = None if not len(xx) else [int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
        node['visible_pixels'] = int(mask.sum()); node['visible'] = bool(mask.any())
        if not mask.any() and node['reason'] is None:
            node['reason'] = 'no_final_pixel_contribution'
        node['raster_stability'] = stability
    return baseline, relevance, nodes, masks


def render_document(browser, code, width, height, svg=False, asset_receipts=None,baseline_accept=None):
    context = browser.new_context(viewport={'width': width, 'height': height},
                                  device_scale_factor=1, java_script_enabled=True,
                                  reduced_motion='reduce')
    page = context.new_page()
    def route_resource(route):
        url=route.request.url
        if not url.startswith(('http:','https:')):
            route.continue_();return
        if asset_receipts is not None and route.request.resource_type in ('image','document'):
            from asset_cache import resolve
            resolved=resolve(url)
            if resolved:
                data,receipt=resolved;asset_receipts.append(receipt)
                route.fulfill(body=data,content_type=receipt['content_type']);return
        if asset_receipts is not None:
            asset_receipts.append(dict(state='blocked_unverified_asset',url=url,resource_type=route.request.resource_type))
        route.abort()
    page.route('**/*',route_resource)
    if svg:
        code = '<!doctype html><style>html,body{margin:0;padding:0;background:white}svg{display:block}</style>' + code
    # Chromium script-disabled contexts can stall Playwright's style/screenshot
    # helpers. Block document scripts with CSP while retaining tool callbacks.
    csp = '<meta http-equiv="Content-Security-Policy" content="script-src \'none\'; object-src \'none\'">'
    doctype = re.match(r'\s*<!doctype[^>]*>', code, flags=re.I)
    offset = doctype.end() if doctype else 0
    code = code[:offset] + csp + code[offset:]
    try:
        # Keep an explicit source document and reproducible file navigation.
        with tempfile.TemporaryDirectory(prefix='selection-v2-') as directory:
            document = Path(directory) / 'document.html'
            document.write_text(code)
            page.goto(document.as_uri(), wait_until='load', timeout=20000)
            return contribution(page,baseline_accept=baseline_accept)
    finally:
        context.close()


def save_result(directory, baseline, relevance, nodes):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(baseline).save(directory / 'render.png')
    Image.fromarray((relevance*255).astype('uint8')).save(directory / 'relevance.png')
    (directory / 'elements.json').write_text(json.dumps(nodes, ensure_ascii=False, indent=2))
