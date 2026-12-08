"""CPU fine metrics on existing images; renderer strings are not OCR ground truth."""
from collections import Counter
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab, deltaE_ciede2000


def edit(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def f1(a, b):
    a, b = Counter(a), Counter(b)
    return 2*sum((a & b).values())/max(1, sum(a.values())+sum(b.values()))


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = max(0, a[2]-a[0])*max(0, a[3]-a[1])+max(0, b[2]-b[0])*max(0, b[3]-b[1])-inter
    return inter/max(union, 1e-12)


def text_scores(reference, generated):
    rt, gt = [x['text'] for x in reference], [x['text'] for x in generated]
    matched = []
    if rt and gt:
        cost = np.array([[edit(a, b)/max(1, len(a), len(b)) for b in gt] for a in rt])
        ii, jj = linear_sum_assignment(cost)
        matched = list(zip(ii.tolist(), jj.tolist()))
    used_r, used_g = {i for i, _ in matched}, {j for _, j in matched}
    errors = sum(edit(rt[i], gt[j]) for i, j in matched)
    errors += sum(len(t) for i, t in enumerate(rt) if i not in used_r)
    errors += sum(len(t) for j, t in enumerate(gt) if j not in used_g)
    cer = errors/max(1, sum(map(len, rt)))
    # Geometry uses exact strings, so changing content cannot create a spurious match.
    box_iou, center = 0., 0.
    for label in set(rt):
        rr = [t['bbox'] for t in reference if t['text'] == label]
        gg = [t['bbox'] for t in generated if t['text'] == label]
        if not gg:
            continue
        quality = np.array([[iou(a, b) for b in gg] for a in rr])
        ii, jj = linear_sum_assignment(-quality)
        box_iou += quality[ii, jj].sum()
        for i, j in zip(ii, jj):
            rc = (np.array(rr[i][:2])+rr[i][2:])/2
            gc = (np.array(gg[j][:2])+gg[j][2:])/2
            center += max(0., 1-float(np.linalg.norm(rc-gc))/np.sqrt(2))
    numerals = lambda ts: re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?', ' '.join(ts))
    return dict(text_cer=float(cer), text_char_score=max(0., 1-float(cer)),
                text_exact_f1=f1(rt, gt), numeric_f1=f1(numerals(rt), numerals(gt)),
                text_bbox_iou=float(box_iou/max(1, len(rt))),
                text_center_score=float(center/max(1, len(rt))),
                scope='visible renderer strings; not OCR or independent annotation')


def color_scores(ref, generated, mask):
    # Fixed reference union ROI; do not choose a favorable generated ROI.
    points = np.flatnonzero(mask.reshape(-1))
    if not len(points):
        raise ValueError('Empty reference color ROI')
    points = points[np.linspace(0, len(points)-1, min(4096, len(points)), dtype=int)]
    r = np.asarray(ref, dtype=float).reshape(-1, 3)[points]/255
    g = np.asarray(generated, dtype=float).reshape(-1, 3)[points]/255
    rl, gl = rgb2lab(r[None])[0], rgb2lab(g[None])[0]
    de = float(deltaE_ciede2000(rl, gl).mean())
    # Chroma-only location-independent palette coverage, evaluated separately.
    # This may find the right color in the wrong location; it is not a layout score.
    all_g = np.asarray(generated).reshape(-1, 3)
    all_g = all_g[np.linspace(0, len(all_g)-1, min(16384, len(all_g)), dtype=int)]
    labs = rgb2lab(all_g[None].astype(float)/255)[0]
    chromatic = labs[np.linalg.norm(labs[:, 1:], axis=1) > 12]
    target = np.median(rl[np.linalg.norm(rl[:, 1:], axis=1) > 12], axis=0)
    palette_de = float(np.min(deltaE_ciede2000(target[None], chromatic))) if len(chromatic) else None
    return dict(roi_deltaE00=de, roi_color_score=float(np.exp(-de/20)),
                palette_deltaE00=palette_de,
                palette_color_score=float(np.exp(-palette_de/20)) if palette_de is not None else 0.,
                scope='ROI color also responds to geometry; palette coverage ignores location')


def validate():
    r = [dict(text='Title 2026', bbox=[.1, .1, .4, .2]), dict(text='Note', bbox=[.1, .8, .2, .9])]
    same = text_scores(r, r)
    assert same['text_cer'] == 0 and same['text_exact_f1'] == 1 and same['text_bbox_iou'] > .999
    changed = [dict(t) for t in r]; changed[0] = dict(text='Wrong 2027', bbox=r[0]['bbox'])
    assert text_scores(r, changed)['numeric_f1'] == 0 and text_scores(r, changed)['text_cer'] > 0
    moved = [dict(t) for t in r]; moved[1] = dict(text='Note', bbox=[.7, .8, .8, .9])
    assert text_scores(r, moved)['text_cer'] == 0 and text_scores(r, moved)['text_bbox_iou'] < 1
    a = np.full((8, 8, 3), [38, 120, 184], dtype=np.uint8)
    b = np.full((8, 8, 3), [199, 72, 56], dtype=np.uint8)
    mask = np.ones((8, 8), dtype=bool)
    assert color_scores(a, a, mask)['roi_deltaE00'] < 1e-10
    assert color_scores(a, b, mask)['roi_deltaE00'] > 20
    # Sharma reference CIEDE2000 pair, independent of image conversion.
    de = float(deltaE_ciede2000(np.array([[50., 2.6772, -79.7751]]), np.array([[50., 0., -82.7485]]))[0])
    assert abs(de-2.0425) < 0.0001
    return dict(state='passed', identity=True, wrong_text_and_number_detected=True,
                movement_preserves_text_but_changes_geometry=True,
                wrong_color_detected=True, CIEDE2000_reference=de)
