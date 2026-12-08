"""Separate pixel agreement from completeness of the visibility mapping."""
import re
import html


def active_scripts(code):
    for attrs,body in re.findall(r'<script\b([^>]*)>(.*?)</script\s*>',code,re.I|re.S):
        kind=re.search(r'\btype\s*=\s*[\"\']([^\"\']+)',attrs,re.I)
        if kind and kind.group(1).lower() in ('application/json','application/ld+json'):continue
        if body.strip() or re.search(r'\bsrc\s*=',attrs,re.I):return True
    return bool(re.search(r'\bonload\s*=',code,re.I))


def contract(candidate):
    if candidate['task']=='svg':
        if active_scripts(candidate['code']) or re.search(r'<(?:animate(?:Motion|Transform)?|set)\b',candidate['code'],re.I):
            return dict(verified=False,reason='animated_svg_frame_contract_unverified')
        return dict(verified=True,reason=None)
    if candidate['task']!='web':return dict(verified=True,reason=None)
    if active_scripts(candidate['code']):return dict(verified=False,reason='scripted_document_contract_unverified')
    unresolved=[a for a in candidate.get('assets',[]) if a.get('state')!='cached' and
                a.get('resource_type') in ('image','font','stylesheet','document')]
    # A missing relative image may be a tiny part of a large screenshot. Whole
    # image mean error alone cannot certify its visibility or alt-text mapping.
    sources=re.findall(r'<img\b[^>]*\bsrc\s*=\s*[\"\']([^\"\']*)',candidate['code'],re.I)
    cached={a['url'] for a in candidate.get('assets',[]) if a.get('state')=='cached'}
    if unresolved or any(s and not html.unescape(s).startswith(('data:','blob:')) and html.unescape(s) not in cached for s in sources):
        return dict(verified=False,reason='unverified_visual_assets')
    return dict(verified=True,reason=None)
