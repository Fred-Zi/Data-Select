"""CPU reference-only calibration and template overview, before model interventions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from layer_followup_data import ROOT, FAMILIES
from layer_study_cpu import metrics, load_clip_embedding
from runtime import atomic_json


def main():
    pairs=[]
    for split in ['dev','test']:pairs+=json.loads((ROOT/f'{split}_manifest.json').read_text())['pairs']
    # One scene per attribute and family, not additional independent templates.
    chosen={}
    for p in pairs:
        if p['split']=='dev':chosen.setdefault((p['template_family'],p['attribute']),p)
    embedding=load_clip_embedding();rows=[]
    for p in chosen.values():
        b=p['b'];rendered=json.loads(Path(b['image']).with_suffix('.render.json').read_text())
        cross=metrics(p,b['code'],b['image'],rendered,p['a'],embedding)
        self_scores=metrics(p,b['code'],b['image'],rendered,b,embedding)
        assert all(abs(v-1)<1e-5 for v in self_scores.values()),p['id']
        rows.append(dict(pair=p['id'],template=p['template_family'],attribute=p['attribute'],
            split=p['split'],reference_cross=cross))
        print('reference calibration',p['id'],flush=True)
    atomic_json(ROOT/'reference_sensitivity.json',dict(state='passed',self_scores_checked=len(rows),rows=rows,
        scope='Dev reference metric sensitivity only; no test metric scoring or model generation',
        known_limits='TreeBLEU normalizes numeric/string attributes; CLIP is text-sensitive; renderer text is not OCR'))
    fig,axes=plt.subplots(4,4,figsize=(16,11))
    for ax,(task,family) in zip(axes.flat,[(t,f) for t in FAMILIES for f in FAMILIES[t]]):
        p=next(p for p in pairs if p['template_family']==task+'/'+family)
        ax.imshow(Image.open(p['a']['image']));ax.axis('off')
        ax.set_title(f"{task}/{family} [{p['split']}]",fontsize=11)
    fig.suptitle('16 controlled template families - whole families held out',fontsize=17)
    fig.tight_layout();fig.savefig(ROOT/'template_overview.png',dpi=130);plt.close(fig)


if __name__=='__main__':main()
