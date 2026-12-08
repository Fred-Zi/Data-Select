"""Reference-code candidates with explicit input/answer provenance.

Candidates are accepted only after rendering against the actual input image.
An edit target is never used to annotate the pre-edit screenshot.
"""
import re
from audit import normalize_code, task_from_code


def fenced_blocks(text):
    # Require fences on their own lines: prose mentioning ```html is not code.
    return [m.group(2).strip() for m in re.finditer(
        r'^\s*```([\w+-]*)[ \t]*\n(.*?)^\s*```[ \t]*$', text, re.M | re.S)]


def reference_candidates(sample):
    prompt = sample.get('prompt', '')
    candidates = []
    for block in fenced_blocks(prompt):
        task = task_from_code(block)
        if task in ('web', 'svg', 'python_chart'):
            candidates.append(dict(provenance='input_code', code=block, task=task))
    # Janus web_edit has an unfenced, explicitly labelled original document.
    match = re.search(r'(?:^|\n)Code:\s*\n(.*?)(?:\nThe webpage screenshot:|\Z)', prompt, re.S)
    if match:
        code = match.group(1).strip()
        if task_from_code(code) == 'web':
            candidates.append(dict(provenance='input_code', code=code, task='web'))
    if sample.get('source_task', sample.get('task')) != 'web_edit':
        answer = sample.get('code', '')
        blocks = fenced_blocks(answer)
        # A sole executable document inside explanatory text is unambiguous.
        code = blocks[0] if len(blocks) == 1 else normalize_code(answer)
        candidates.append(dict(provenance='supervised_reference', code=code,
                               task=task_from_code(code)))
    unique = []
    seen = set()
    for candidate in candidates:
        if candidate['code'] not in seen:
            seen.add(candidate['code']); unique.append(candidate)
    return unique
