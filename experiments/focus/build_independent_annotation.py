"""Standalone input-only annotation pack; candidate masks revealed after commit."""
import base64
import json
from pathlib import Path
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    audit=ROOT/'visibility/full_pool_audit_200_v4'
    samples=json.loads((audit/'manifest.json').read_text())['examples'];rows=[]
    def data(path):return 'data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()
    for sample in sorted(samples,key=lambda s:s['id']):
        status=json.loads((Path(sample['output'])/'render_status.json').read_text())
        row=dict(id=sample['id'],sample_id=sample['sample_id'],task=sample.get('source_task',sample['task']),
                 dataset=sample['dataset'],eligible=bool(status.get('alignment_verified')),
                 status=status['state'],reason=status.get('failure_reason'))
        if sample.get('input'):row.update(image=data(sample['input']),width=sample['width'],height=sample['height'])
        if row['eligible']:row['candidate_mask']=data(Path(sample['output'])/'relevance.png')
        rows.append(row)
    template='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>独立可见区域标注</title>
    <style>[hidden]{display:none!important}body{font:15px system-ui;margin:20px;color:#222}header{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ddd;z-index:2}button,select,input{margin:4px;padding:8px}#stage{position:relative;margin:20px auto;touch-action:none;border:1px solid #888;width:fit-content}canvas{display:block;max-width:100%;height:auto}#ink{position:absolute;inset:0;width:100%;height:100%}#meta{white-space:pre-wrap}#output{max-width:100%;border:1px solid #aaa}</style>
    <header><strong>根据原输入图独立标注实际可见的绘制区域</strong>
    <div>先标注、保存，再显示候选掩码。标注者身份与未审核状态会随结果导出；此页面不会自动通过实验质量门。</div>
    <select id="sample"></select><button id="prev">上一条</button><button id="next">下一条</button>
    <label>标注者 <input id="reviewer" placeholder="填写姓名或明确的模型标识"></label>
    <select id="kind"><option value="human">人工标注</option><option value="model">模型辅助标注</option></select>
    <select id="tool"><option value="brush">画笔</option><option value="erase">橡皮</option></select>
    <label>原图笔宽 <input id="size" type="number" value="8" min="1" max="100" style="width:60px"></label>
    <button id="clear">清空</button><button id="commit">保存本条并对比</button><button id="verify-status">核验本条不支持状态</button><button id="export">导出标注JSON</button>
    <input id="import" type="file" accept="application/json"><span id="saved"></span></header>
    <p>白色表示可见绘制，黑色表示不相关。隐藏、裁剪外和被完全遮挡部分留黑；背景是否为画布或实际绘制按预先约定标注，无法判断时保留未审核。</p>
    <pre id="meta"></pre><div id="stage"><canvas id="original"></canvas><canvas id="ink"></canvas></div>
    <p id="metric">尚未提交；候选掩码保持隐藏。</p><canvas id="output" hidden></canvas>
    <script>const records=__RECORDS__;const $=id=>document.getElementById(id);let index=0,down=false,drawn=false,generation=0;
    const original=$('original'),ink=$('ink'),ctx=ink.getContext('2d',{willReadFrequently:true});let annotations={},revealed=new Set(),lastPoint=null;
    records.forEach((r,i)=>{const o=new Option(r.id+(r.eligible?' [可评分]':' ['+r.status+']'),i);$('sample').add(o)});
    function load(url){return new Promise((resolve,reject)=>{const im=new Image;im.onload=()=>resolve(im);im.onerror=reject;im.src=url})}
    async function show(){const current=++generation,r=records[index];$('sample').value=index;$('output').hidden=true;$('metric').textContent='尚未提交；候选掩码保持隐藏。';
      $('meta').textContent=JSON.stringify({id:r.id,dataset:r.dataset,task:r.task,state:r.status,reason:r.reason,annotation_status:annotations[r.id]?'已保存':'未审核'},null,2);
      $('stage').hidden=!r.image;drawn=false;if(!r.image)return;const im=await load(r.image);if(current!==generation)return;
      original.width=ink.width=r.width;original.height=ink.height=r.height;original.style.width=Math.min(1200,r.width)+'px';$('stage').style.maxWidth='100%';
      original.getContext('2d').drawImage(im,0,0);ctx.clearRect(0,0,ink.width,ink.height);
      if(annotations[r.id]?.mask_png){const a=await load(annotations[r.id].mask_png);if(current!==generation)return;ctx.drawImage(a,0,0);drawn=true;}}
    function point(e){const r=ink.getBoundingClientRect();return [(e.clientX-r.left)*ink.width/r.width,(e.clientY-r.top)*ink.height/r.height]}
    function paint(e){const [x,y]=point(e);ctx.globalCompositeOperation=$('tool').value==='erase'?'destination-out':'source-over';ctx.fillStyle=ctx.strokeStyle='rgba(0,200,90,0.65)';ctx.lineWidth=Number($('size').value);ctx.lineCap='round';if(lastPoint){ctx.beginPath();ctx.moveTo(...lastPoint);ctx.lineTo(x,y);ctx.stroke()}ctx.beginPath();ctx.arc(x,y,Number($('size').value)/2,0,Math.PI*2);ctx.fill();lastPoint=[x,y];drawn=true;}
    ink.onpointerdown=e=>{down=true;lastPoint=null;ink.setPointerCapture(e.pointerId);paint(e)};ink.onpointermove=e=>{if(down)paint(e)};ink.onpointerup=()=>{down=false;lastPoint=null};
    $('clear').onclick=()=>{ctx.clearRect(0,0,ink.width,ink.height);drawn=false};
    $('prev').onclick=()=>{index=(index+records.length-1)%records.length;show()};$('next').onclick=()=>{index=(index+1)%records.length;show()};$('sample').onchange=()=>{index=Number($('sample').value);show()};
    $('commit').onclick=async()=>{const r=records[index],reviewer=$('reviewer').value.trim();if(!reviewer||!drawn){alert('请填写标注者并完成本条标注；无法判断时保留未审核。');return}
      const pixels=ctx.getImageData(0,0,ink.width,ink.height).data;const binary=new Uint8Array(ink.width*ink.height);for(let i=0;i<binary.length;i++)binary[i]=pixels[4*i+3]>0?1:0;
      annotations[r.id]={id:r.id,sample_id:r.sample_id,width:r.width,height:r.height,reviewer,reviewer_kind:$('kind').value,independent_before_candidate_reveal:!revealed.has(r.id),review_status:'mask_committed',mask_png:ink.toDataURL(),saved_at:new Date().toISOString()};
      $('saved').textContent='已保存 '+Object.keys(annotations).length+' 条（请导出文件以持久保存）';
      if(!r.candidate_mask){$('metric').textContent='本条无可信候选掩码，标注已保留，不计算IoU。';return}
      const candidate=await load(r.candidate_mask);if(records[index].id!==r.id)return;const out=$('output');out.width=r.width;out.height=r.height;out.getContext('2d').drawImage(candidate,0,0);out.hidden=false;
      revealed.add(r.id);const b=out.getContext('2d').getImageData(0,0,out.width,out.height).data;let inter=0,union=0;for(let i=0;i<binary.length;i++){const v=b[4*i]>0;if(v&&binary[i])inter++;if(v||binary[i])union++}
      const iou=union?inter/union:null;annotations[r.id].candidate_iou=iou;$('metric').textContent='与独立标注的IoU：'+(iou===null?'NA':iou.toFixed(4))+'；仅此条，不代表质量门通过。'};
    $('verify-status').onclick=()=>{const r=records[index],reviewer=$('reviewer').value.trim();if(!reviewer){alert('请填写标注者。');return}if(r.eligible){alert('可评分样本须先独立标注mask；不能用状态核验代替。');return}const note=prompt('核对原图及不支持原因后填写说明；无法判断请取消，保留未审核。');if(!note?.trim())return;annotations[r.id]={id:r.id,sample_id:r.sample_id,width:r.width,height:r.height,reviewer,reviewer_kind:$('kind').value,review_status:'unsupported_verified',status:r.status,reason:r.reason,note:note.trim(),saved_at:new Date().toISOString()};$('saved').textContent='已保存 '+Object.keys(annotations).length+' 条（请导出文件）';show();};
    $('export').onclick=()=>{const report={schema:'selection-v2-independent-mask-v1',manifest:'__MANIFEST__',quality_gate_promoted:false,annotations:Object.values(annotations)};const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'}));link.download='independent_visibility_annotations.json';link.click();URL.revokeObjectURL(link.href)};
    $('import').onchange=async()=>{try{const report=JSON.parse(await $('import').files[0].text());if(report.schema!=='selection-v2-independent-mask-v1')throw Error('标注格式不匹配');for(const r of report.annotations){const source=records.find(x=>x.id===r.id);if(!source||source.sample_id!==r.sample_id||source.width!==r.width||source.height!==r.height)throw Error('样本标识或尺寸不匹配');annotations[r.id]=r;if(r.candidate_iou!==undefined)revealed.add(r.id)}show()}catch(e){alert(e.message)}};show();</script></html>'''
    destination=audit/'independent_annotation.html'
    # Escape '<' in JSON so source document strings cannot terminate the script.
    encoded=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    destination.write_text(template.replace('__RECORDS__',encoded).replace('__MANIFEST__',str(audit/'manifest.json')))
    atomic_json(ROOT/'reports/independent_annotation_pack.json',dict(state='prepared_not_annotated',
        total=len(rows),eligible=sum(r['eligible'] for r in rows),path=str(destination),
        original_images_embedded=True,annotations_created=0,quality_gate_promoted=False))
    print(destination,flush=True)


if __name__=='__main__':main()
