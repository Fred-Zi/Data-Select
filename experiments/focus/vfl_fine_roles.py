"""Retrospective role-specific title and Note-anchor metrics on fixed outputs."""
import ast
from collections import defaultdict
import re

import numpy as np

import vfl_fine_cpu as fine
from vfl_fine_metrics import edit, f1, iou
from runtime import atomic_json


def target_title(pair, side):
    code=fine.Path(pair[side]['code']).read_text()
    if pair['task']=='web': return re.search(r'<h1>(.*?)</h1>',code,re.S).group(1)
    for node in ast.parse(code).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TITLE' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Reference TITLE missing')


def scores(title, reference, generated):
    strings=[t['text'] for t in generated]
    # Best visible string match is a retrieval proxy, not OCR or title-role detection.
    best=min(strings,key=lambda s:edit(title,s)/max(1,len(title),len(s))) if strings else ''
    nums=lambda s:re.findall(r'\d+(?:\.\d+)?',s)
    out=dict(headline_exact=float(title in strings),
        headline_char_score=max(0.,1-edit(title,best)/max(1,len(title))),
        headline_word_f1=f1(title.split(),best.split()),
        headline_numeric_exact=float(nums(title)==nums(best)),
        note_bbox_iou=0.,note_center_score=0.,note_size_score=0.,
        note_center_error=None,note_size_log_error=None)
    rr=[t['bbox'] for t in reference if t['text']=='Note']
    gg=[t['bbox'] for t in generated if t['text']=='Note']
    if rr and gg:
        assert len(rr)==1
        r=np.asarray(rr[0]);g=min(map(np.asarray,gg),key=lambda b:np.linalg.norm((r[:2]+r[2:]-b[:2]-b[2:])/2))
        dist=float(np.linalg.norm((r[:2]+r[2:]-g[:2]-g[2:])/2))/np.sqrt(2)
        size=float(np.abs(np.log(np.maximum(g[2:]-g[:2],1e-9)/np.maximum(r[2:]-r[:2],1e-9))).mean())
        out.update(note_bbox_iou=iou(r,g),note_center_score=max(0.,1-dist),
                   note_size_score=float(np.exp(-size)),note_center_error=dist,note_size_log_error=size)
    return out


def main():
    # Known role-controlled fixtures verify text/geometry can vary separately.
    ref=[dict(text='Note',bbox=[.1,.8,.2,.9]),dict(text='Title 24',bbox=[.1,.1,.4,.2])]
    assert scores('Title 24',ref,ref)['headline_exact']==1
    wrong=[dict(text='Note',bbox=[.7,.8,.8,.9]),dict(text='Title 25',bbox=[.1,.1,.4,.2])]
    check=scores('Title 24',ref,wrong)
    assert check['headline_numeric_exact']==0 and check['note_bbox_iou']==0
    pairs={p['id']:p for p in fine.read(fine.GENERATED/'pairs/manifest.json')['pairs']}
    rows=[];cache={}
    for run in ['baseline','layer_06','layer_08','layer_09','layer_18','layer_30']:
        for path in sorted((fine.ROOT/'existing'/run).glob('*.json')):
            row=fine.read(path);pair=pairs[row['pair']];src=fine.Path(row['source'])
            generated=fine.read(src.with_suffix('.render.json'))['texts'] if row['render_state']=='rendered' else []
            for side in ['a','b']:
                key=(pair['id'],side)
                if key not in cache:
                    cache[key]=(target_title(pair,side),fine.read(fine.Path(pair[side]['image']).with_suffix('.render.json'))['texts'])
                title,ref=cache[key];row[side].update(scores(title,ref,generated))
            atomic_json(fine.ROOT/'roles'/run/path.name,row);rows.append(row)
    assert len(rows)==1152
    baseline={(r['pair'],r['recipient']):r for r in rows if r['run']=='baseline'}
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    names=['headline_exact','headline_char_score','headline_word_f1','headline_numeric_exact',
           'note_bbox_iou','note_center_score','note_size_score']
    for r in rows:
        b=baseline[(r['pair'],r['recipient'])];d,t=r['donor'],r['recipient']
        for metric in names:
            value=(r[d][metric]-r[t][metric])-(b[d][metric]-b[t][metric])
            groups[(r['task'],r['attribute'],r['run'])][metric][r['template_family']].append(value)
    summaries=[]
    for (task,attr,run),metrics in sorted(groups.items()):
        summaries.append(dict(task=task,attribute=attr,run=run,
            effects={m:float(np.mean([np.mean(v) for v in bytemplate.values()])) for m,bytemplate in metrics.items()}))
    atomic_json(fine.ROOT/'role_metrics.json',dict(state='completed',rows=1152,checks=check,
        summaries=summaries,scope='retrospective best-visible-string title retrieval and exact-Note anchor; not OCR/human truth'))
    lines=['# 标题与 Note 锚点细化','',
        '同一批1152输出的回溯诊断。标题在可见渲染文字中寻找最佳字符串匹配；这不是OCR或独立标题检测。',
        'Note位置采用同名文字框；缺失记0。数字为目标方向相对baseline改善。所有层号从0开始。','',
        '|域/干预|层|标题完全匹配|标题字符|标题词F1|标题数字完全匹配|Note框IoU|Note中心|Note尺寸|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        if r['run']=='baseline' or r['attribute'] not in ['text','position']:continue
        lines.append('|'+r['task']+'/'+r['attribute']+'|'+r['run']+'|'+'|'.join(f"{r['effects'][m]:+.4f}" for m in names)+'|')
    lines+=['','当前因果文字干预只改变标题词，未单独改变数字、字体或刻度。因此数字指标能评测输出，尚不能定位数字处理层。',
        '位置只干预Note的水平位置，不能扩展解释为所有元素的位置能力；几何指标要求Note存在。',
        '这里没有L25的生成输出。L8/L25还须等待新的定向VFL测试，不能按本表宣称功能分层。']
    (fine.ROOT/'role_metrics.md').write_text('\n'.join(lines)+'\n')
    print('Role metrics complete',len(rows),flush=True)


if __name__=='__main__':main()
