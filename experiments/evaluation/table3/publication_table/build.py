import csv,json
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
D=Path(__file__).resolve().parent
records=json.loads((D.parent/'table3.json').read_text())
rows={(r['bench'],r['model']):r for r in records}
models=['focus_top','focus_bottom','random','official_full_sft']
names=['Focus-top (L17–20)','Focus-bottom (L17–20)','Random','VinciCoder-8B-SFT (official)']
groups=[('ChartMimic-direct-v2','chart600',['Exec.Rate','Low-L','High-L']),('UniSVG-ISVGEN','svg',['Low-L','High-L','Score']),('Design2Code','web',['Low-L','High-L']),('Image2Struct-plot','plot',['Ren.Succ.','EMS']),('ChemDraw','chem',['Exec.Rate*','Tani.Sim.'])]
supp=[('ChartMimic-direct-v2','chart1800',groups[0][2])]
def values(gs):
    data=[]
    for m in models:
        sample=[]
        for _,b,cols in gs:
            r=rows[b,m]
            assert r['scored']==r['N'] and r['generated']==r['N']
            for col in cols:
                if col=='High-L' and b.startswith('chart'):
                    s=r['luna_high_supplement']
                    assert s['eligible']==s['judged'] and not s['review'] and s['total']==r['N']
                    v=s['full_mean']
                else: v=r['metrics'][col]
                sample.append(v)
        data.append(sample)
    return data
def fmt(x):
    return str(Decimal(str(x)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))
def label(b,c):
    return c+'†' if b.startswith('chart') and c=='High-L' else c
def columns(gs):
    return [f'{g} {label(b,c)}' for g,b,cs in gs for c in cs]
def table(gs,tex=False):
    data=values(gs)
    mx=list(map(max,zip(*data[:3])))
    if tex:
        s=[r'\begin{tabular}{@{}l'+ ''.join('|'+'r'*len(cs) for _,_,cs in gs)+r'@{}}',r'\toprule', r'\textbf{Model} & '+' & '.join(r'\multicolumn{'+str(len(cs))+'}{c'+('|' if i<len(gs)-1 else '')+r'}{\textbf{'+g+'}}' for i,(g,_,cs) in enumerate(gs))+r' \\', ' & '+' & '.join(label(b,c).replace('†',r'$^{\dagger}$').replace('*',r'$^{*}$') for _,b,cs in gs for c in cs)+r' \\',r'\midrule',r'\multicolumn{'+str(len(mx)+1)+r'}{l}{\textit{10\% LoRA SFT (matched training protocol)}} \\']
    else:
        s=['| 模型 | '+' | '.join(columns(gs))+' |','|---|'+'---:|'*len(mx)]
    for i,vs in enumerate(data):
        cells=[(r'\textbf{'+fmt(x)+'}' if tex else '**'+fmt(x)+'**') if i<3 and x==mx[j] else fmt(x) for j,x in enumerate(vs)]
        if tex:
            if i==3: s += [r'\midrule',r'\multicolumn{'+str(len(mx)+1)+r'}{l}{\textit{Full-data SFT reference}} \\']
            s += [' & '.join([names[i].replace('–','--')]+cells)+r' \\']
        else: s+=['| '+' | '.join([names[i]]+cells)+' |']
    if tex: s += [r'\bottomrule',r'\end{tabular}']
    return '\n'.join(s)
pre=r'''\documentclass[border=8pt]{standalone}
\usepackage{booktabs,graphicx}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\begin{document}
\begin{minipage}{21cm}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.17}
{\large\bfseries Four-model evaluation on the VinciCoder benchmarks}\par\smallskip
{\small Bold = best among Focus-top, Focus-bottom and Random in each column. Higher is better.}\par\medskip
\textbf{A. Five-benchmark comparison} \hfill {\small ChartMimic: direct\_600}\par\smallskip
\resizebox{\linewidth}{!}{'''
post=r'''}\par\medskip
\textbf{B. Additional ChartMimic split: direct\_1800}\par\smallskip
{\small '''
notes=r'''}\par\medskip
{\footnotesize $^{\dagger}$ Chart High-L: gpt-6-luna judge; failed renders score zero. The paper used a different judge.\\
$^{*}$ ChemDraw Exec.Rate: generated Python runs and the predicted SMILES parses. UniSVG scores average over successful renders only.\\
The official full-data SFT checkpoint was evaluated locally; it is a reference, not a matched 100\% LoRA run.}
\end{minipage}
\end{document}'''
(D/'results.tex').write_text(pre+table(groups,True)+post+table(supp,True)+notes)
(D/'RESULTS.md').write_text('# VinciCoder 五项基准：四模型实测\n\n各列均为百分制、越高越好。**粗体仅比较三个使用相同协议的 10% LoRA 策略**；第四行为作者全量 SFT 权重在本机的实测，不是本地 100% LoRA 对照，也不是论文的 SFT+ViRL 行。\n\n![四模型评测结果](results.png)\n\n## 主表（Chart direct_600）\n\n'+table(groups)+'\n\n## 补充（Chart direct_1800）\n\n'+table(supp)+'\n\n主表每个模型的五域输入数依次为 600、1,000、484、100、128。两套 Chart 分开统计，未确认论文使用的精确样本 ID。† Chart High-L 用 gpt-6-luna 替代论文的 GPT-4V，按全分母统计，未渲染记零；两个 split 共 8,479 个成功渲染输出均已完成严格验收。UniSVG 按成功渲染的样本求均值，四行分母依次为 764、762、758、859。* ChemDraw Exec.Rate 要求生成的 Python 可执行且预测 SMILES 可解析。\n\n[原始汇总](../table3.json) · [裁判验收](../luna_chart_high/PROGRESS.md)\n')
with (D/'results.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['Model',*['direct_600 '+c if c.startswith('ChartMimic') else c for c in columns(groups)],*['direct_1800 '+c for c in columns(supp)]])
    for n,a,b in zip(names,values(groups),values(supp)): w.writerow([n,*map(fmt,a+b)])
