"""Apply the original ChartMimic visual rubric to each successfully rendered chart."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit

import requests

if __package__:
    from .score import save, write_reports
else:
    from score import save, write_reports


DEFAULT_BASE_URL = 'https://api.poixe.com/v1'
DEFAULT_MODEL = 'gpt-6-luna'
RUBRIC = Path(__file__).with_name('chartmimic-rubric') / 'gpt-4-vision-preview.json'
RUBRIC_SHA = '463b62a432da41c753d85c1129038c11121322c32a62d01d37bc3f44af92c0d7'
FINAL_SCORE = re.compile(r'^\s*\*{0,2}Score\s*:\s*\*{0,2}\s*(\d+(?:\.\d+)?)'
                         r'(?:\s*/\s*100)?\s*\*{0,2}\s*(?:---\s*)?\Z', re.I | re.M)
CHART = {'chart600', 'chart1800'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rubric():
    prompt = read(RUBRIC)['instruction']
    if sha(prompt.encode()) != RUBRIC_SHA:
        raise ValueError('ChartMimic rubric checksum mismatch')
    return prompt


def completion_url(base_url):
    url = urlsplit(base_url)
    if url.scheme not in ('http', 'https') or not url.hostname or url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError('Provide an API base URL without credentials, a query or a fragment')
    value = base_url.rstrip('/')
    return value if value.endswith('/chat/completions') else value + '/chat/completions'


@dataclass
class Sample:
    sid: str
    original: Path
    render: Path
    cache: Path
    signature: dict


def collect(inputs, out, split, rows, endpoint, model):
    samples = []
    namespace = sha(json.dumps([endpoint, model, RUBRIC_SHA]).encode())[:20]
    for row in rows:
        sid = row['id']
        if not sid or Path(sid).name != sid or sid in ('.', '..'):
            raise ValueError(f'Invalid sample ID in {split}')
        local = read(out / 'scores' / split / f'{sid}.json')
        if local['id'] != sid or local['metrics']['execution'] not in (0, 1):
            raise ValueError(f'Invalid execution metric for {split}/{sid}')
        if not local['metrics']['execution']:
            continue
        original = inputs / row['image']
        render = out / 'renders' / split / f'{sid}.png'
        signature = dict(model=model, endpoint=endpoint, rubric_sha256=RUBRIC_SHA,
                         reference_sha256=sha(original.read_bytes()), render_sha256=sha(render.read_bytes()),
                         prediction_sha256=local['signature']['prediction_sha256'])
        if local['signature']['image_sha256'] != signature['reference_sha256']:
            raise ValueError(f'Reference image changed since scoring: {split}/{sid}')
        if local.get('render_sha256', signature['render_sha256']) != signature['render_sha256']:
            raise ValueError(f'Rendered image changed since scoring: {split}/{sid}')
        samples.append(Sample(sid, original, render, out/'judge'/namespace/split/f'{sid}.json', signature))
    return samples


def cached(sample):
    if sample.cache.is_file():
        data = read(sample.cache)
        value = data.get('score')
        if data.get('signature') == sample.signature and type(value) in (int, float) and 0 <= value <= 100:
            return value
    return None


def judge_one(sample, prompt, key, cancel):
    if cancel.is_set():
        return
    signature = sample.signature
    content = [{'type': 'text', 'text': prompt}]
    for path, expected in [(sample.original, signature['reference_sha256']), (sample.render, signature['render_sha256'])]:
        data = path.read_bytes()
        if sha(data) != expected:
            raise ValueError(f'Image changed during judging: {path.name}')
        encoded = base64.b64encode(data).decode('ascii')
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded}})
    payload = dict(model=signature['model'], messages=[dict(role='user', content=content)],
                   stream=False, max_completion_tokens=3000)
    for attempt in range(4):
        if cancel.is_set():
            return
        wait_seconds = 2 ** attempt
        try:
            reply = requests.post(signature['endpoint'], json=payload,
                                  headers={'Authorization': 'Bearer ' + key},
                                  timeout=(15, 150), allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError) as exc:
            issue = type(exc).__name__
        except requests.RequestException as exc:
            # Some requests exceptions contain a copy of the Authorization header.
            raise RuntimeError(f'Judge HTTP client failed ({type(exc).__name__})') from None
        else:
            try:
                body = reply.json()
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}
            issue = f'HTTP {reply.status_code}'
            retry_after = str(reply.headers.get('Retry-After', ''))
            if retry_after.isdecimal():
                wait_seconds = max(wait_seconds, min(float(retry_after), 60))
            if reply.status_code == 200:
                choices = body.get('choices')
                choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                message = choice.get('message') or {}
                text = message.get('content') if isinstance(message, dict) else None
                match = FINAL_SCORE.search(text) if isinstance(text, str) else None
                if body.get('model') != signature['model']:
                    raise RuntimeError('Judge returned a different model ID from the requested one')
                if choice.get('finish_reason') == 'stop' and match and 0 <= float(match[1]) <= 100:
                    save(sample.cache, dict(id=sample.sid, signature=signature, score=float(match[1])))
                    return
                issue = 'missing or invalid final Score, or truncated reply'
            elif (reply.status_code == 400 and 'max_completion_tokens' in payload
                  and 'max_completion_tokens' in str(body.get('error', ''))
                  and re.search('unknown|unsupported|unrecognized|not supported|unexpected|not permitted',
                                str(body.get('error', '')), re.I)):
                payload['max_tokens'] = payload.pop('max_completion_tokens')
            elif (reply.status_code not in (408, 429) and reply.status_code < 500
                  or re.search(r'insufficient[_ .-]?(balance|quota)|余额不足', str(body.get('error', '')), re.I)):
                raise RuntimeError(f'Judge request failed ({issue}); check the API credential, model and endpoint')
        if attempt < 3 and not cancel.is_set():
            time.sleep(wait_seconds)
    raise RuntimeError(f'Judge request for {sample.sid} failed after 4 attempts ({issue})')


def summarize(report, values, eligible, endpoint, model):
    n = report['requested']
    complete = len(values) == eligible
    report['judge'] = dict(model=model, endpoint=endpoint, rubric_sha256=RUBRIC_SHA, rendered=eligible,
                           accepted=len(values), complete=complete)
    report['metrics_percent']['high_l'] = sum(values)/n if complete and n else None
    report['metrics_percent']['high_l_rendered_only'] = sum(values)/eligible if complete and eligible else None


def judge(inputs, out, splits, limit=None, *, api_key, base_url=DEFAULT_BASE_URL, model=DEFAULT_MODEL, workers=4):
    """Fill local Chart reports with High-L. Cached paid results survive interruptions."""
    inputs, out = Path(inputs), Path(out)
    chart_splits = [s for s in splits if s in CHART]
    if not chart_splits:
        return
    if not model or workers < 1 or (limit is not None and limit < 1):
        raise ValueError('Expected a judge model, a positive worker count and a positive limit')
    endpoint = completion_url(base_url)
    with (out / '.scoring.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = []
        summaries = []
        for split in chart_splits:
            rows = read(inputs / f'{split}.json')[:limit]
            report_path = out / 'reports' / f'{split}.json'
            report = read(report_path)
            if not report['complete'] or report['requested'] != len(rows) or report['scored'] != len(rows):
                raise ValueError(f'{split}: complete local scoring with the same --limit before judging')
            samples = collect(inputs, out, split, rows, endpoint, model)
            known = []
            for sample in samples:
                value = cached(sample)
                if value is None:
                    jobs.append(sample)
                else:
                    known.append(value)
            summarize(report, known, len(samples), endpoint, model)
            save(report_path, report)
            summaries.append((report_path, report, samples))
        write_reports(out)
        if not jobs:
            return
        if not api_key or not api_key.strip():
            raise ValueError('Set a judge API key for the rendered ChartMimic samples')
        api_key = api_key.strip()
        if not api_key.isascii() or any(not 33 <= ord(c) <= 126 for c in api_key):
            raise ValueError('The judge API key contains whitespace or non-printable characters')
        prompt = rubric()
        cancel = threading.Event()
        def run_sample(sample):
            try:
                judge_one(sample, prompt, api_key, cancel)
            except BaseException:
                cancel.set()
                raise
        print(f'Chart High-L: {len(jobs)} rendered charts to judge with {model}', flush=True)
        try:
            # Verify model, endpoint and credentials on a single uncached request first.
            run_sample(jobs[0])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                try:
                    for i, _ in enumerate(pool.map(run_sample, jobs[1:]), 2):
                        if i % 50 == 0:
                            print(f'Chart High-L: {i}/{len(jobs)} new requests processed', flush=True)
                finally:
                    cancel.set()
        finally:
            for path, report, samples in summaries:
                values = [v for s in samples if (v := cached(s)) is not None]
                summarize(report, values, len(samples), endpoint, model)
                save(path, report)
            write_reports(out)
