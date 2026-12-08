"""Analytic pixel truth: hidden ancestors, clipping, occlusion, SVG transforms."""
import json
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from runtime import atomic_json, update_protocol
from visibility import render_document, save_result

OUT = Path('/storage/zjs/res/selection_v2/visibility/synthetic')


def rect_mask(x0, y0, x1, y1):
    m = np.zeros((96, 160), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def main():
    html = '''<!doctype html><style>html,body{margin:0;background:white}div{position:absolute}</style>
      <div id="hidden-parent" style="opacity:0"><div id="hidden" style="left:0;top:0;width:20px;height:20px;background:red"></div></div>
      <div id="outside" style="left:180px;top:0;width:20px;height:20px;background:red"></div>
      <div style="left:10px;top:10px;width:40px;height:30px;overflow:hidden"><div id="clipped" style="left:20px;top:0;width:40px;height:30px;background:blue"></div></div>
      <div id="occluded" style="left:70px;top:10px;width:20px;height:20px;background:red"></div>
      <div style="left:70px;top:10px;width:20px;height:20px;background:green"></div>
      <div id="partial" style="left:110px;top:10px;width:40px;height:30px;background:blue"></div>
      <div style="left:130px;top:10px;width:20px;height:30px;background:green"></div>
      <div id="duplicate" style="opacity:0;left:0;top:60px;width:10px;height:10px;background:red"></div>
      <div id="duplicate" style="left:20px;top:60px;width:10px;height:10px;background:blue"></div>'''
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="160" height="96" viewBox="10 20 160 96">
      <defs><clipPath id="cp"><rect x="20" y="30" width="20" height="20"/></clipPath></defs>
      <rect id="svg-clipped" x="20" y="30" width="50" height="30" fill="blue" clip-path="url(#cp)"/>
      <g transform="translate(80 40) rotate(90)"><rect id="rotated" x="0" y="0" width="20" height="10" fill="red"/></g>
      <g opacity="0"><rect id="svg-hidden" width="60" height="60" fill="green"/></g>
      <rect id="svg-occluded" x="110" y="30" width="20" height="20" fill="red"/>
      <rect x="110" y="30" width="20" height="20" fill="green"/>
    </svg>'''
    truth = [dict(hidden=None, outside=None, occluded=None,
                  clipped=rect_mask(30, 10, 50, 40), partial=rect_mask(110, 10, 130, 40)),
             {'svg-hidden':None, 'svg-occluded':None,
              'svg-clipped':rect_mask(10, 10, 30, 30), 'rotated':rect_mask(60, 20, 70, 40)}]
    reports = []
    with sync_playwright() as pw:
        print('Starting Chromium reference visibility', flush=True)
        browser = pw.chromium.launch(args=['--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage'])
        try:
            for index, code in enumerate((html, svg)):
                print('Rendering synthetic case', index, flush=True)
                base, relevance, nodes, masks = render_document(browser, code, 160, 96, svg=bool(index))
                save_result(OUT / str(index), base, relevance, nodes)
                if index==0:
                    duplicate=[n for n in nodes if n['original_id']=='duplicate']
                    assert [n['visible'] for n in duplicate]==[False,True],duplicate
                for key, expected in truth[index].items():
                    got = masks[key]
                    if expected is None:
                        assert not got.any(), f'{key}: hidden element contributes pixels'
                        reports.append(dict(id=key, hidden=True, pixels=0))
                    else:
                        union = (got | expected).sum()
                        iou = float((got & expected).sum()/union)
                        assert iou >= .99, f'{key}: IoU={iou}'
                        reports.append(dict(id=key, iou=iou, pixels=int(got.sum())))
        finally:
            browser.close()
    atomic_json('/storage/zjs/res/selection_v2/reports/visibility_validation.json', dict(state='passed', tests=reports))
    update_protocol('quality_gates', {'visibility_synthetic_verified': True})
    print(json.dumps(reports), flush=True)


if __name__ == '__main__':
    main()
