from pathlib import Path
from html import escape
import json,base64,statistics as st
D=Path(__file__).resolve().parent
def dump(obj):return json.dumps(obj,ensure_ascii=False).replace('<','\\u003c')
cs=json.loads((D/'cases.json').read_text());data={};table=[]; pairs=[]; stored={}
for c in cs:
 key=c['id'];d=D/key;data[key]=dict(c=c,img='data:image/png;base64,'+base64.b64encode((d/'input.png').read_bytes()).decode(),runs={})
 for arm in ['pre','post']:
  for mode in ['matched','free']:
   p=d/f'{arm}_{mode}.json'
   if not p.exists():continue
   r=json.loads(p.read_text());data[key]['runs'][arm+'_'+mode]=r
   for role in (['button HTML','button CSS'] if c['kind']=='web' else ['bar call']):
    rr=[t for t in r['rows'] if t['role']==role]; own=[];wrong=[]
    for t in rr:
     i=c['labels'].index(t['region']);own.append(t['fraction'][i]);wrong.append(t['fraction'][1-i])
    f=lambda a: f'{100*st.mean(a):.2f}' if a else '—'
    effect=(st.mean(own)-st.mean(wrong))*100 if rr else None
    stored[key,mode,role,arm]=effect
    table.append([key,{'pre':'SFT 前','post':'SFT 后'}[arm],mode,role,f'{len(rr)}/{len(r["rows"])}',f(own),f(wrong),'—' if effect is None else f'{effect:+.2f}', '达到上限' if r['truncated'] else '完整'])
for k,m,role,a in stored:
 if a=='pre' and stored[k,m,role,a] is not None and stored.get((k,m,role,'post')) is not None:
  pairs.append([k,m,role,f'{stored[k,m,role,"pre"]:+.2f}',f'{stored[k,m,role,"post"]:+.2f}',f'{stored[k,m,role,"post"]-stored[k,m,role,"pre"]:+.2f}'])
matrix=[]
for key,d in data.items():
 for rk,r in d['runs'].items():
  for role in sorted({t['role'] for t in r['rows'] if t['role']}):
   a,b=d['c']['labels'];sets=[[t for t in r['rows'] if t['role']==role and t['region']==n] for n in (a,b)]
   means=[[100*st.mean(t['fraction'][i] for t in group) if group else None for i in range(2)] for group in sets]
   fmt=lambda x:'—' if x is None else f'{x:.2f}'
   delta=lambda i:fmt(means[i][i]-means[1-i][i]) if all(sets) else '—'
   matrix.append([key,rk,role,a+' / '+b,len(sets[0]),len(sets[1]),*[fmt(x) for row in means for x in row],delta(0),delta(1)])

count=sum(len(c['runs']) for c in data.values())
def tab(rows):return ''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)
head='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>生成代码时，模型在看哪里？</title><style>body{max-width:1170px;margin:30px auto;padding:0 18px;font:16px/1.6 system-ui;color:#183447}h1,h2{line-height:1.2}button,select,input{font:inherit}table{border-collapse:collapse}td,th{padding:5px 9px;border-bottom:1px solid #ced9dd;text-align:right}canvas{max-width:100%;background:white;border:1px solid #abc}pre{white-space:pre-wrap;background:#f4f7f7;padding:10px;max-height:240px;overflow:auto}mark{background:#ffcf69}#num{width:6em}.hint{color:#455d6b}</style><h1>生成 HTML / Python 时，注意力是否落在对应元素？</h1>'''
page=head+f'<p><b>已测 {count}/16 个样例×模型×轨道组合。</b> '+('测量齐全。' if count==16 else '报告尚未完成；空白表示没有结果。')+'</p>'
page+='''<p>4 张受控输入：两个同尺寸按钮或两根同尺寸柱，第二张交换左右位置。金框是第一个元素，青框是第二个。matched：两模型预测同一参考代码；free：各自贪心生成，直接记录在线 KV cache 解码的 attention。Qwen3-VL-8B-Instruct 对比 Vinci Random 10% 最终 SFT。主指标是 L17–20 逐层图内归一后取平均：对应元素的份额减去另一同类元素份额。仅限案例，不作总体显著性或因果判断。</p>
<h2>逐 token 检查</h2><select id="caseSel"></select> <select id="arm"><option value="pre">SFT 前</option><option value="post">SFT 后</option></select> <select id="mode"><option value="matched">相同代码前缀</option><option value="free">实际自由生成</option></select><br>
<canvas id="img" width="640" height="360"></canvas><br><label><input id="heat" type="checkbox" checked>显示当前 token 热图（逐 token 显示归一，强弱比较请读数值）</label><br>
<label>token 下标 <input id="num" type="number" min="0" value="0"></label> <input id="pos" type="range" min="0" value="0" style="width:55%"><div id="vals"></div><pre id="code"></pre>
<canvas id="curve" width="1020" height="140"></canvas><p class="hint">折线：每个输出 token 的图内注意力比例，蓝线=第一个元素，红线=第二个；纵轴 0–100%。点图或拖动滑块逐个查看。没有唯一元素的 token 也保留两列数值。</p>
<h2>同一案例 SFT 前后变化（百分点）</h2><table><tr><th>案例</th><th>轨道</th><th>语句</th><th>前：对应−对照</th><th>后：对应−对照</th><th>后减前</th></tr>'''+tab(pairs)+'''</table><h2>各组明细</h2><table><tr><th>案例</th><th>模型</th><th>轨道</th><th>语句</th><th>归属 token/所有</th><th>对应 %</th><th>对照 %</th><th>差 pp</th><th>生成</th></tr>'''+tab(table)+'''</table><h2>同一区域：写它 vs 写另一个元素</h2><p>每行是一张 2×2 矩阵：AA 表示写 A 的代码时看区域 A 的比例，BA 表示写 B 时看同一个区域 A。最后两列直接检验每个元素是否在写到自己时获得更多图内注意力（百分点）。</p><table><tr><th>样例</th><th>轨道</th><th>语句</th><th>A / B</th><th>A tokens</th><th>B tokens</th><th>AA %</th><th>AB %</th><th>BA %</th><th>BB %</th><th>AA−BA</th><th>BB−AB</th></tr>'''+tab(matrix)+'''</table><p>统计单元：明确归属某个元素的 token。共享 CSS、跨元素调用、无法解析的片段不强配。指标衡量注意力与代码所指对象是否一致，不等价于输出正确；free 两模型输出可能不同，不能按 token 序号配对。历史输出份额包括已生成的代码围栏和任何非代码内容。</p><script>const DATA='''+dump(data)+''';
const el=id=>document.getElementById(id);let regionImage=null, r=null, c=null, h=null, revision=0;
for(const k of Object.keys(DATA))el('caseSel').add(new Option(k,k));
function load(){let rev=++revision;const d=DATA[el('caseSel').value];c=d.c;r=d.runs[el('arm').value+'_'+el('mode').value];h=r?atob(r.heat):null;regionImage=new Image;regionImage.onload=()=>{if(rev===revision)draw()};regionImage.src=d.img;for(const id of ['pos','num']){el(id).max=r?r.rows.length-1:0;el(id).value=0;}draw();}
function draw(){const j=Number(el('pos').value),t=r?.rows[j],can=el('img'),ctx=can.getContext('2d');ctx.clearRect(0,0,can.width,can.height);if(regionImage?.complete&&regionImage.naturalWidth)ctx.drawImage(regionImage,0,0,640,360);
if(t&&el('heat').checked){const [gh,gw]=r.grid;for(let y=0;y<gh;y++)for(let x=0;x<gw;x++){let v=h.charCodeAt(j*gh*gw+y*gw+x)/255;ctx.fillStyle='rgba(230,35,100,'+(v*.85)+')';ctx.fillRect(x*640/gw,y*360/gh,640/gw,360/gh);}}c.boxes.forEach(([x,y,u,v],i)=>{ctx.strokeStyle=i?'#00ad9d':'#ffb000';ctx.lineWidth=3;ctx.strokeRect(x,y,u-x,v-y);});
el('vals').textContent=t?('token '+j+' = '+JSON.stringify(t.piece)+'；归属：'+(t.region||'无唯一对应区域')+'；图内占比 '+c.labels.map((n,i)=>n+' '+(100*t.fraction[i]).toFixed(2)+'%（面积倍率 '+t.lift[i].toFixed(2)+'）').join(' / ')+'；整图 attention '+(100*t.image).toFixed(2)+'%，历史输出 '+(100*t.history).toFixed(2)+'%，其余 '+(100*t.other).toFixed(2)+'%'):'本组合尚未测量';
let pre=el('code');pre.replaceChildren();if(t){pre.append(document.createTextNode(r.rows.slice(0,j).map(z=>z.piece).join('')));let mark=document.createElement('mark');mark.textContent=t.piece;pre.append(mark,document.createTextNode(r.rows.slice(j+1).map(z=>z.piece).join('')));pre.scrollTop=Math.max(0,mark.offsetTop-pre.offsetTop-80);}
let g=el('curve').getContext('2d'),W=1020,H=140;g.clearRect(0,0,W,H);if(t){for(let i=0;i<2;i++){g.strokeStyle=i?'#db5c3d':'#2182ad';g.beginPath();r.rows.forEach((u,k)=>{let x=k*W/Math.max(1,r.n-1),y=H-4-u.fraction[i]*(H-8);if(k)g.lineTo(x,y);else g.moveTo(x,y)});g.stroke();}g.fillRect(j*W/Math.max(1,r.n-1),0,1,H);}}
for(const id of ['caseSel','arm','mode'])el(id).onchange=load;
function seek(j){el('pos').value=el('num').value=Math.max(0,Math.min(r?r.n-1:0,Math.round(j)||0));draw();}
el('pos').oninput=e=>seek(e.target.value);el('num').oninput=e=>seek(e.target.value);el('curve').onclick=e=>seek(e.offsetX/el('curve').clientWidth*(r?r.n-1:0));el('heat').onchange=draw;load();</script>'''
p=D/'report.tmp';p.write_text(page);p.replace(D/'report.html')
print(f'report {count}/16',flush=True)
