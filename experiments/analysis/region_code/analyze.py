import re,ast,numpy as np
def mappings(src,case):
    names=case['labels']; spans=[]
    def add(a,b,name,role):
        spans.append((a,b,name,role))
    if case['kind']=='web':
        for i,n in enumerate(names):
            for m in re.finditer(r'<button\b[^>]*>[\s\S]*?</button\s*>',src,re.I):
                plain=re.sub('<[^>]*>','',m[0]); labs=[x for x in names if re.search(r'\b'+x+r'\b',plain,re.I)]
                if labs==[n]:add(*m.span(),n,'button HTML')
            for m in re.finditer(r'(?:^|(?<=[>{}]))\s*([^{}<>]+)\{([^{}]*)\}',src,re.M):
                selector=m[1].strip()
                # Only selectors for a single named control. Grouped/global CSS remains NA.
                if re.fullmatch(r'(?:button)?[#.]'+re.escape(n),selector,re.I):add(*m.span(),n,'button CSS')
    else:
        lines=src.splitlines(keepends=True);starts=np.cumsum([0]+list(map(len,lines))).tolist()
        for m in re.finditer(r'(?:\b\w+\.)?barh?\s*\(',src):
            # Find extent of this call, not neighboring calls on the same line.
            for k in (x.end()+m.end() for x in re.finditer(r'\)',src[m.end():])):
                s=src[m.start():k]
                try: obj=ast.parse(s,mode='eval').body
                except (ValueError,SyntaxError):continue
                if not isinstance(obj,ast.Call):break
                matched=[n for n in names if any(isinstance(v,ast.Constant) and isinstance(v.value,str) and v.value.casefold()==n.casefold() for v in ast.walk(obj))]
                if len(matched)==1:add(m.start(),k,matched[0],'bar call')
                break
    return spans
def token_bytes(tok,ids):
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy()
    for b in range(256):
        if b not in bs:cs.append(256+len(cs)-188);bs.append(b)
    inv=dict(zip(map(chr,cs),bs)); special=set(tok.all_special_ids)
    pieces=[(s.encode() if i in special else bytes(inv[c] for c in s)) for i,s in zip(ids,tok.convert_ids_to_tokens(ids))]
    src=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert b''.join(pieces).decode('utf-8',errors='replace')==src
    return src,pieces
def token_roles(src,pieces,case):
    spans=[(len(src[:a].encode()),len(src[:b].encode()),label,role) for a,b,label,role in mappings(src,case)]
    roles=[];lo=0
    for p in pieces:
        # Permit leading/trailing whitespace of a merged token across a span boundary.
        a=lo+len(p)-len(p.lstrip());b=lo+len(p.rstrip())
        hit=set((n,r) for l,h,n,r in spans if a<b and l<=a and b<=h)
        if not p.strip():hit=set((n,r) for l,h,n,r in spans if l<=lo and lo+len(p)<=h)
        roles.append(next(iter(hit)) if len(hit)==1 else (None,None));lo+=len(p)
    return roles
