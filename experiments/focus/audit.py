"""Streaming full-pool audit; images remain in their source files.

One resumable SQLite index per source file, four bounded CPU workers. This is
an ingestion audit, not the final eligibility/split decision. No GT images are
silently made into inputs and no unsupported sample receives a zero score.
"""
import argparse
import fcntl
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import time

from runtime import atomic_json

ROOT = Path('/storage/zjs')
REVISION = '974a038fb6f695e7a935112d4df430926fc468b3'


def normalize_code(text):
    text = str(text or '').replace('\r\n', '\n').strip()
    match = re.fullmatch(r'```[^\n]*\n(.*?)\n?```', text, re.S)
    return (match.group(1) if match else text).strip()


def task_from_code(code):
    low = code.lower()
    # A website containing an inline SVG is still a website.
    if '<html' in low or '<!doctype html' in low or '<body' in low:
        return 'web'
    if '\\documentclass' in code or '\\begin{tikzpicture}' in code:
        return 'latex'
    if 'matplotlib' in low or 'plt.' in low:
        return 'python_chart'
    if re.match(r'(?:<\?xml[^>]*>\s*)?(?:<!--.*?-->\s*)*<svg\b', normalize_code(code), re.I | re.S):
        return 'svg'
    if 'manim' in low:
        return 'manim'
    return 'other_code'


def image_info(raw):
    import base64
    import numpy as np
    from PIL import Image, ImageOps
    from scipy.fft import dctn
    if isinstance(raw, dict):
        if raw.get('bytes') is not None:
            raw = raw['bytes']
        elif raw.get('path'):
            return dict(status='external_path_unresolved', path=raw['path'])
        else:
            return dict(status='missing_bytes')
    if raw is None:
        return dict(status='missing')
    if isinstance(raw, str):
        raw = base64.b64decode(raw.split(',')[-1], validate=True)
    result = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    try:
        with Image.open(io.BytesIO(raw)) as source:
            im = ImageOps.exif_transpose(source)
            result.update(width=im.width, height=im.height, format=source.format)
            gray = im.convert('L').resize((32, 32), Image.Resampling.LANCZOS)
            freq = dctn(np.asarray(gray, dtype=np.float32), type=2, norm='ortho')[:8, :8].ravel()
            bits = freq > np.median(freq[1:])
            bits[0] = False
            result.update(phash=''.join(f'{x:02x}' for x in np.packbits(bits)), status='decoded')
    except Exception as exc:
        result.update(status='decode_error', error=type(exc).__name__ + ':' + str(exc)[:160])
    return result


def records(path, dataset):
    import pyarrow as pa
    if dataset == 'vinci':
        with pa.memory_map(str(path), 'r') as source:
            for batch in pa.ipc.open_stream(source):
                for start in range(0, len(batch), 64):
                    yield from batch.slice(start, 64).to_pylist()
    else:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()


def audit_file(job):
    out=Path(job[3])
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _audit_file(job)


def _audit_file(job):
    dataset, path_str, revision, out_str = job
    path, out = Path(path_str), Path(out_str)
    marker = out.with_suffix('.complete.json')
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['source_size'] == path.stat().st_size and result['source'] == str(path):
            return result
    db = sqlite3.connect(out)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS records (row_index INTEGER PRIMARY KEY, sample_id TEXT, task TEXT, task_inferred INTEGER, operation TEXT, code_hash TEXT, code_chars INTEGER, prompt_chars INTEGER, image_count INTEGER, images_json TEXT, status TEXT, metadata_json TEXT)')
    last = db.execute('SELECT MAX(row_index) FROM records').fetchone()[0]
    skip = 0 if last is None else last + 1
    start = time.time()
    rows = []
    count = skip
    for index, record in enumerate(records(path, dataset)):
        if index < skip:
            continue
        if dataset == 'vinci':
            answer = record.get('assistant_content') or ''
            prompt = record.get('user_content') or ''
            images = [record['image']] if record.get('image') else []
            task = task_from_code(answer)
            sample_id = 'vinci:' + path.stem + ':' + str(index)
            meta = dict(task_source='code_heuristic_pending_source_recovery')
        else:
            messages = record.get('messages') or []
            answer = '\n'.join(str(m.get('content') or '') for m in messages if m.get('role') == 'assistant')
            prompt = '\n'.join(str(m.get('content') or '') for m in messages if m.get('role') != 'assistant')
            images = record.get('images') or []
            task = path.name.split('-')[0]
            sample_id = 'janus:' + str(record.get('uuid') or (path.stem + ':' + str(index)))
            meta = dict(category=record.get('category'), roles=[m.get('role') for m in messages],
                        image_role='unverified_until_message_contract_audit')
        code = normalize_code(answer)
        info = [image_info(im) for im in images]
        operation = 'edit_or_refine' if re.search(r'\b(edit|refine|modify|improve|fix)\b', prompt, re.I) else 'generation'
        status = 'ingested_pending_protocol_audit'
        if not code or not prompt:
            status = 'empty_text'
        elif any(i['status'] != 'decoded' for i in info):
            status = 'image_problem'
        meta.update(urls=re.findall(r'https?://[^\s<>"\]]+', prompt)[:16])
        rows.append((index, sample_id, task, int(dataset == 'vinci'), operation,
                     hashlib.sha256(code.encode()).hexdigest(), len(code), len(prompt), len(images),
                     json.dumps(info, ensure_ascii=False), status, json.dumps(meta, ensure_ascii=False)))
        count = index + 1
        if len(rows) >= 128:
            db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', rows)
            db.commit()
            rows.clear()
            atomic_json(out.with_suffix('.progress.json'), dict(dataset=dataset, source=str(path),
                         rows=count, resumed_at=skip, elapsed_seconds=time.time()-start))
    if rows:
        db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', rows)
        db.commit()
    result = dict(dataset=dataset, revision=revision, source=str(path), source_size=path.stat().st_size,
                  index=str(out), rows=db.execute('SELECT COUNT(*) FROM records').fetchone()[0],
                  tasks=dict(db.execute('SELECT task,COUNT(*) FROM records GROUP BY task')),
                  statuses=dict(db.execute('SELECT status,COUNT(*) FROM records GROUP BY status')),
                  image_counts=dict(db.execute('SELECT image_count,COUNT(*) FROM records GROUP BY image_count')),
                  elapsed_seconds=time.time()-start)
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    atomic_json(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['vinci', 'janus'], required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.dataset == 'vinci':
        paths = sorted((ROOT / 'data/VinciCoder-1.6M-SFT/train').glob('data-*.arrow'))
        overrides=ROOT/'data/manifests/vinci/source_overrides.json'
        if overrides.exists():
            repaired=json.loads(overrides.read_text())
            paths=[Path(repaired[p.name]['replacement']) if p.name in repaired else p for p in paths]
        revision = REVISION
        expected_files=len(json.loads((ROOT/'data/VinciCoder-1.6M-SFT/train/state.json').read_text())['_data_files'])
    else:
        paths = sorted((ROOT / 'data/JanusCode-800K/data').glob('*.parquet'))
        revision = json.loads((ROOT / 'data/JanusCode-800K/snapshot.json').read_text())['revision']
        expected_files=sum(f.endswith('.parquet') for f in json.loads((ROOT/'data/JanusCode-800K/snapshot.json').read_text())['files'])
    if not paths:
        raise RuntimeError('No complete source files available')
    out = ROOT / 'data/manifests' / args.dataset / 'files'
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.dataset, str(p), revision, str(out / (p.stem + '.sqlite'))) for p in paths]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(audit_file, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            summary = dict(dataset=args.dataset, revision=revision, state='auditing',
                           completed_files=len(results), total_files=expected_files, available_files=len(paths),
                           completed_rows=sum(r['rows'] for r in results),
                           files=sorted(results, key=lambda x: x['source']))
            atomic_json(ROOT / 'res/selection_v2/reports' / (args.dataset + '_audit.json'), summary)
            print(json.dumps({k: v for k, v in result.items() if k != 'image_counts'}), flush=True)
    summary['state'] = 'ingestion_audited' if len(paths)==expected_files else 'partial_ingestion_audited'
    if args.dataset=='vinci':
        expected_rows=json.loads((ROOT/'data/VinciCoder-1.6M-SFT/train/dataset_info.json').read_text())['splits']['train']['num_examples']
        summary['expected_rows']=expected_rows
        summary['source_rows_complete']=summary['completed_rows']==expected_rows
        if not summary['source_rows_complete']:summary['state']='local_source_row_count_mismatch'
    summary['pending'] = ['message_input_target_contract', 'token_lengths', 'benchmark_contamination',
                          'global_duplicate_groups', 'common_eligibility', 'visibility_support', 'frozen_split']
    atomic_json(ROOT / 'res/selection_v2/reports' / (args.dataset + '_audit.json'), summary)


if __name__ == '__main__':
    main()
