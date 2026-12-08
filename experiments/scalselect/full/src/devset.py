import json,re,unicodedata
from catalog import *
def family(task,msgs):
    q=next((m['content'] for m in msgs if m['role']=='user'),'')
    if task=='web_edit':q=re.split(r'\n\s*Code:\s*\n',q,maxsplit=1,flags=re.I)[0]
    q=unicodedata.normalize('NFKC',q.casefold()).replace('<image>',' ')
    q=re.sub(r'"[^"\n]*"|“[^”\n]*”|\d+(?:\.\d+)?',' value ',q)
    return digest(task+'|'+re.sub(r'\s+',' ',q).strip())
def build():
    rows=list(map(json.loads,P('../manifests/janus_10000.jsonl').open()))
    result=[];hold=set()
    for task in ['demo','web_edit']:
        available=sorted((r for r in rows if r['images'] and r['task']==task and 0<r['seq_len']<=8192),key=lambda r:digest('42|full-visual-dev|'+r['record_key']))
        count=0
        for r in available:
            g=family(task,r['messages'])
            if g in hold:continue
            hold.add(g);result.append(r);count+=1
            if count==16:break
        assert count==16
    assert len({r['record_key'] for r in result})==32
    P('configs/janus_visual_dev.jsonl').write_text(''.join(compact(r)+'\n' for r in result))
    atomic('configs/janus_dev_templates.json',sorted(hold))
if __name__=='__main__':build()
