"""CPU reference sensitivity calibration; no model layer inference."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from layer_study_cpu import ROOT, metrics, load_clip_embedding
from runtime import atomic_json


def main():
    embedding=load_clip_embedding()
    pairs=json.loads((ROOT/'pilot_manifest.json').read_text())['pairs']
    rows=[]
    for p in pairs:
        rendered=json.loads(Path(p['b']['image']).with_suffix('.render.json').read_text())
        cross=metrics(p,p['b']['code'],p['b']['image'],rendered,p['a'],embedding)
        self_scores=metrics(p,p['b']['code'],p['b']['image'],rendered,p['b'],embedding)
        assert all(abs(v-1)<1e-5 for v in self_scores.values()),self_scores
        rows.append(dict(pair=p['id'],task=p['task'],attribute=p['attribute'],cross=cross,
                         self=self_scores,visible_change_fraction=p['change_fraction']))
        print(p['id'],json.dumps(cross),flush=True)
    atomic_json(ROOT/'reference_metric_calibration.json',dict(state='passed',rows=rows,
        scope='Reference sensitivity only, not intervention results or layer-localization evidence',
        limitations=['Two parameter scenes and two renderer templates only',
            'Text from renderer objects, not OCR',
            'Global color histogram is translation invariant and not ROI color error',
            'Native CLIP center crop may remove changed text; fullcanvas is separately labelled',
            'Flat or near-flat reference metrics cannot establish layer independence']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['clip','clip_fullcanvas','treebleu','code_bleu','text_f1','note_position','color_hist_intersection']
    fig,ax=plt.subplots(figsize=(12,5))
    data=np.array([[r['cross'][m] for m in names] for r in rows])
    im=ax.imshow(data,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(len(names)),names,rotation=20,ha='right')
    ax.set_yticks(range(len(rows)),[r['pair'] for r in rows])
    for y in range(len(rows)):
        for x in range(len(names)):ax.text(x,y,f'{data[y,x]:.3f}',ha='center',va='center',color='black' if data[y,x]>.6 else 'white')
    ax.set_title('Reference A/B similarity - calibration only, no layer inference')
    fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(ROOT/'reference_metric_calibration.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(13,9))
    for i,attr in enumerate(['text','color','position','structure']):
        for j,task in enumerate(['chart','web']):
            p=next(p for p in pairs if p['task']==task and p['attribute']==attr)
            for s,side in enumerate(['a','b']):
                ax=axes[i,2*j+s];ax.imshow(Image.open(p[side]['image']));ax.axis('off')
                ax.set_title(f'{task} {attr} {side.upper()}')
    fig.suptitle('Controlled reference pairs - exploratory synthetic scenes')
    fig.tight_layout();fig.savefig(ROOT/'reference_pairs.png',dpi=130);plt.close(fig)


if __name__=='__main__':main()
