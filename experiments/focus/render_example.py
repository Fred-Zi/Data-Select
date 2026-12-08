"""Isolated, timeout-controlled reference rendering for one diagnostic record."""
import argparse
import copy
from contextlib import chdir
import io
import json
import os
from pathlib import Path
import tempfile
import traceback

import numpy as np
from PIL import Image
from audit import normalize_code
from runtime import atomic_json
from visibility import save_result
from source_mapping import reference_candidates
from visibility_contract import contract

RENDER_VERSION = '20261029-input-reference-v4-preflight-paint'


def alignment(input_image, base):
    same_shape = input_image.shape == base.shape
    mean_error = float(np.abs(input_image.astype(float)-base.astype(float)).mean()/255) if same_shape else None
    # Keep the original strict input alignment rule. Renderer corrections do
    # not license matching a different output to the input screenshot.
    return dict(same_shape=same_shape, mean_rgb_error=mean_error,
                input_size=[int(input_image.shape[1]),int(input_image.shape[0])],
                render_size=[int(base.shape[1]),int(base.shape[0])],
                alignment_verified=bool(same_shape and mean_error <= .01))


def render_chart(code, input_image):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    if not hasattr(cm, 'get_cmap'):
        def get_cmap(name=None, lut=None):
            cmap=matplotlib.colormaps.get_cmap(name)
            return cmap if lut is None else cmap.resampled(lut)
        cm.get_cmap=get_cmap
    from matplotlib.figure import Figure
    from chart_visibility import figure_visibility
    captures=[]
    original=Figure.savefig;original_show=Figure.show
    close=plt.close;show=plt.show
    def capture(fig, kwargs):
        if len(captures) >= 8:raise ValueError('More than 8 candidate figure outputs')
        # Retain the figure AT output time, before later clf/cla mutations.
        # Figure's pickle/deepcopy hook otherwise registers the copy in pyplot,
        # making a following plt.clf() clear our snapshot instead of the source.
        manager=fig.canvas.manager;fig.canvas.manager=None
        try:snapshot=copy.deepcopy(fig)
        finally:fig.canvas.manager=manager
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(snapshot)
        captures.append((snapshot, dict(kwargs)))
    def intercept(fig, *args, **kwargs):capture(fig, kwargs)
    def show_all(*args, **kwargs):
        for number in plt.get_fignums():capture(plt.figure(number), {})
    Figure.savefig=intercept;Figure.show=lambda fig,*a,**k:capture(fig,{})
    plt.show=show_all;plt.close=lambda *a,**k:None
    try:
        with tempfile.TemporaryDirectory(prefix='selection-chart-') as temp:
            with chdir(temp):
                exec(compile(code, '<dataset-chart>', 'exec'), {'__name__':'__main__'})
        if not captures:
            for number in plt.get_fignums():capture(plt.figure(number), {})
    finally:
        Figure.savefig=original;Figure.show=original_show;plt.close=close;plt.show=show
    if not captures:raise ValueError('No drawn figure; input/render contract unverified')
    ranked=[];previews=[]
    for index,(fig,kwargs) in enumerate(captures):
        options={k:v for k,v in kwargs.items() if k not in ('fname','format','backend','metadata','pil_kwargs')}
        buf=io.BytesIO();original(fig,buf,format='png',**options)
        preview=np.asarray(Image.open(buf).convert('RGB'))
        previews.append(preview)
        match=alignment(input_image,preview)
        ranked.append((match['mean_rgb_error'] if match['same_shape'] else float('inf'),index))
    _, index=min(ranked)
    fig,kwargs=captures[index]
    if not alignment(input_image,previews[index])['alignment_verified']:
        base=previews[index]
        plt.close('all')
        return base,np.zeros(base.shape[:2],dtype=np.float32),[]
    result=figure_visibility(fig,kwargs)
    plt.close('all')
    return result


def render_candidate(candidate, sample, input_image):
    task=candidate['task'];code=candidate['code']
    if task == 'python_chart':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.close('all')
        with matplotlib.rc_context():
            try:return render_chart(code,input_image)
            finally:plt.close('all')
    if task == 'svg':
        from svg_visibility import svg_visibility
        return svg_visibility(code,sample['width'],sample['height'])
    if task != 'web':raise ValueError('Unsupported executable reference type: '+task)
    from playwright.sync_api import sync_playwright
    from visibility import render_document
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu','--no-sandbox','--disable-dev-shm-usage'])
        try:
            receipts=[];candidate['assets']=receipts
            base,relevance,nodes,_=render_document(browser,code,sample['width'],sample['height'],asset_receipts=receipts,
                baseline_accept=lambda base:alignment(input_image,base)['alignment_verified'] and contract(candidate)['verified'])
            return base,relevance,nodes
        finally:browser.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('sample');args=ap.parse_args()
    sample=json.loads(Path(args.sample).read_text())
    directory=Path(sample['output'])
    try:
        input_image=np.asarray(Image.open(sample['input']).convert('RGB'))
        candidates=reference_candidates(sample);attempts=[];best=None;best_error=float('inf')
        for candidate in candidates:
            try:
                base,relevance,nodes=render_candidate(candidate,sample,input_image)
                match=alignment(input_image,base)
                verification=contract(candidate)
                match['pixel_alignment_verified']=match['alignment_verified']
                match['visibility_contract_verified']=verification['verified']
                match['alignment_verified']=bool(match['alignment_verified'] and verification['verified'])
                attempts.append(dict(provenance=candidate['provenance'],task=candidate['task'],**match))
                error=match['mean_rgb_error'] if match['same_shape'] else float('inf')
                if best is None or (match['alignment_verified'] and not best[4]['alignment_verified']) or (
                        match['alignment_verified']==best[4]['alignment_verified'] and error < best_error):
                    best=(base,relevance,nodes,candidate,match);best_error=error
                if match['alignment_verified']:break
            except Exception as exc:
                attempts.append(dict(provenance=candidate['provenance'],task=candidate['task'],
                                     error=type(exc).__name__+':'+str(exc)[:500]))
                if hasattr(exc,'before'):
                    Image.fromarray(exc.before).save(directory/'unstable_before.png')
                    Image.fromarray(exc.after).save(directory/'unstable_after.png')
        if best is None:
            errors=' '.join(a.get('error','') for a in attempts)
            infrastructure=any(term in errors for term in ('Protocol error','TargetClosedError','Browser closed','ENOSPC'))
            unstable='Non-deterministic rendering' in errors
            atomic_json(directory/'render_status.json',dict(state='render_unstable' if unstable else 'render_failed',version=RENDER_VERSION,
                        attempts=attempts,focus_support='pending_infrastructure' if infrastructure else 'pending_determinism' if unstable else 'unsupported_render',
                        failure_reason='renderer_infrastructure' if infrastructure else 'renderer_nondeterminism' if unstable else 'source_or_renderer_unsupported'))
            return
        base,relevance,nodes,candidate,match=best
        save_result(directory,base,relevance,nodes)
        atomic_json(directory/'reference.json',dict(provenance=candidate['provenance'],task=candidate['task'],
                    code=candidate['code'],version=RENDER_VERSION,assets=candidate.get('assets',[])))
        reason=None
        if not match['alignment_verified']:
            import re
            if re.search(r'<script\b',candidate['code'],re.I):reason='scripted_document_contract_unverified'
            elif re.search(r'(?:src|href)=[\"\'](?:https?://|rick\.)',candidate['code'],re.I):reason='reference_mismatch_or_unresolved_assets'
            else:reason='reference_does_not_reproduce_input'
            if not match['visibility_contract_verified']:reason=contract(candidate)['reason']
        atomic_json(directory/'render_status.json',dict(state='rendered',version=RENDER_VERSION,**match,
             visible_elements=sum(n['visible'] for n in nodes),excluded_elements=sum(not n['visible'] for n in nodes),
             focus_support='pending_attention' if match['alignment_verified'] else 'unsupported_alignment',
             reference_provenance=candidate['provenance'],attempts=attempts,
             cached_assets=sum(a['state']=='cached' for a in candidate.get('assets',[])),
             unresolved_assets=sum(a['state']!='cached' for a in candidate.get('assets',[])),
             failure_reason=reason,
             renderer='cairosvg_pixel_contribution' if candidate['task']=='svg' else 'pixel_contribution_reference',document_scripts='blocked'))
    except Exception as exc:
        if hasattr(exc,'before'):
            Image.fromarray(exc.before).save(directory/'unstable_before.png')
            Image.fromarray(exc.after).save(directory/'unstable_after.png')
        atomic_json(directory/'render_status.json',dict(state='render_failed',error=type(exc).__name__+':'+str(exc)[:500],
                                                        focus_support='unsupported_render'))
        traceback.print_exc()
        raise


if __name__=='__main__':main()
