"""Publish only after exact ID coverage and membership checks."""
from prepare import D,put
import json,math,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def load(kind):
 out={}
 for p in sorted(D.glob(kind+'-*.jsonl')):
  for line in p.open():
   r=json.loads(line);assert r['id'] not in out;out[r['id']]=r
 return out
def ppl_summary():
 groups=dict(json.loads((D/'ppl.json').read_text()));p=load('ppl');assert set(groups)==set(p) and len(p)==187308
 for i,v in p.items():
  assert v["arm"]==groups[i] and v["t"]>0 and math.isfinite(v["nll"]) and math.isclose(math.exp(v["nll"]/v["t"]),v["ppl"],rel_tol=1e-7)
 out={}
 for label,b in [('Top',1),('Bottom',2),('Top-only',1),('Bottom-only',2)]:
  vals=[v['ppl'] for i,v in p.items() if (groups[i]==b if 'only' in label else groups[i]&b)]
  assert all(math.isfinite(v) for v in vals) and len(vals)==(54424 if 'only' in label else 132884)
  out[label]=dict(n=len(vals),mean_sample_ppl=math.fsum(vals)/len(vals))
 diff=out['Top']['mean_sample_ppl']-out['Bottom']['mean_sample_ppl']
 assert np.isclose(diff,(out['Top-only']['mean_sample_ppl']-out['Bottom-only']['mean_sample_ppl'])*54424/132884)
 put('ppl_result.json',dict(groups=out,top_minus_bottom=diff))
 return out,diff
def make_report(panel,e,out,diff,dest,focus_label):
 assert set(e)==set(panel) and len(e)==6000
 rng=np.random.default_rng(42);rows=[];tests=[]
 fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
 for ax,task in zip(axes,sorted(set(r['task'] for r in panel.values()))):
  ids=[i for i,r in panel.items() if r['task']==task]
  H={i:float(np.mean(e[i]['H'])) for i in ids}
  threshold=np.median([H[i] for i in ids if panel[i]['split']=='dev'])
  ids=[i for i in ids if panel[i]['split']=='confirm'];ax.scatter([H[i] for i in ids],[panel[i]['focus'] for i in ids],s=4,alpha=.3);ax.axvline(threshold,color='grey');ax.set(xlabel='Normalised image attention entropy',ylabel=focus_label,title=task)
  for hi in [False,True]:
   group=[i for i in ids if (H[i]>=threshold)==hi]
   for arm in (0,1,2):
    q=[i for i in group if panel[i]['arm']==arm]
    rows.append(dict(domain=task,high_H=hi,arm=['other','top','bottom'][arm],n=len(q),M=float(np.mean([np.mean(e[i]['M']) for i in q])) if q else None))
   for null in ['null','position_null']:
    clusters=collections.defaultdict(list);percent=[]
    for i in group:
     v=e[i];a=np.asarray(v[null]);f=np.mean(v['F'])
     if a.size:
      clusters[panel[i]['group']].append(f-a.mean());percent.append(float(((a<f).sum()+.5*(a==f).sum())/len(a)))
    rr=dict(domain=task,high_H=hi,control=null,entropy_cut=float(threshold),eligible=len(group),matched=len(percent),clusters=len(clusters))
    if clusters:
     stats=np.array([(sum(v),len(v)) for v in clusters.values()]);boots=[]
     for _ in range(3000):
      s,n=stats[rng.integers(len(stats),size=len(stats))].sum(0);boots.append(s/n)
     rr.update(excess=sum(stats[:,0])/sum(stats[:,1]),ci95=np.quantile(boots,[.025,.975]).tolist(),median_percentile=float(np.median(percent)),ci_domains_bonferroni=np.quantile(boots,[.025/3,1-.025/3]).tolist())
    tests.append(rr)
 fig.savefig(dest/'focus_entropy.png',dpi=180);plt.close(fig)
 (dest/'entropy_result.json').write_text(json.dumps(dict(focus=focus_label,descriptive_quadrants=rows,confirm_null_contrasts=tests),allow_nan=False))
 lines=['# Vinci 诊断实测','', '| 语料 | 样本数 | 平均样本 PPL |','|---|---:|---:|']+[f"| {k} | {v['n']} | {v['mean_sample_ppl']:.6f} |" for k,v in out.items()]+['',f'Top − Bottom = {diff:.6f}。','','![Focus 与注意力熵](focus_entropy.png)','','|确认集域|熵|伪区域|可匹配/总计|真实减伪区域均值 [95% CI]|','|---|---|---|---:|---|']
 if not out:lines=['# 3090 注意力熵（6,000 条）','','![Focus 与注意力熵](focus_entropy.png)','','|确认集域|熵|伪区域|可匹配/总计|真实减伪区域均值 [95% CI]|','|---|---|---|---:|---|']
 for r in tests:
  val=('%0.4f [%0.4f, %0.4f]'%(r['excess'],*r['ci95'])) if 'excess' in r else 'NA'
  lines.append(f"| {r['domain']} | {'高' if r['high_H'] else '低'} | {r['control']} | {r['matched']}/{r['eligible']} | {val} |")
 (dest/'RESULTS.md').write_text('\n'.join(lines)+'\n')
def main():
 out,diff=ppl_summary()
 panel={r['id']:r for r in json.loads((D/'panel.json').read_text())}
 make_report(panel,load('entropy'),out,diff,D,'Historical Focus')
if __name__=='__main__':main()
