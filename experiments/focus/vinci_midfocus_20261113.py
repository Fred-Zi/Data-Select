"""Full eligible Vinci pool: visible Focus L17..20, matched 10% top/bottom.

CPU render producers publish compact masks before GPU jobs are queued. GPU
jobs may drain other ready chunks while their base model is resident. Neither
failed infrastructure nor missing scores becomes a low Focus score.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from datetime import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import tempfile
import time

import numpy as np

from runtime import atomic_json, disk_reserve_gib

HOME = Path('/storage/zjs')
CODE = HOME/'code/selection_v2'
ROOT = HOME/'res/selection_v2/focus_mid17_20_20261113'
MANIFESTS = HOME/'data/manifests/training_focus_mid17_20_20261113'
RANDOM = HOME/'data/manifests/training_10pct_20261101/vinci_random10.json'
SPLIT = HOME/'data/manifests/global_v2/frozen_20261030/split.sqlite'
RUNS = HOME/'res/selection_v2/runs'
PY = HOME/'environ/conda-envs/ms-swift-env/bin/python'
LAYERS = [17, 18, 19, 20]
PRODUCERS = 2
CHUNK_SIZE = 256
SUPPORTED_TASKS = {'python_chart', 'svg', 'web'}
DEPS = ['adapter.py', 'attention.py', 'focus.py', 'image_budget.py',
        'native_train_data.py', 'render_example.py', 'source_mapping.py',
        'visibility.py', 'visibility_contract.py', 'svg_visibility.py',
        'chart_visibility.py', 'asset_cache.py', 'train_subset.py',
        'train_midfocus_20261113.py', 'vinci_midfocus_20261113.py']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reserve(extra=0):
    if shutil.disk_usage(ROOT).free < (disk_reserve_gib()+extra)*2**30:
        raise RuntimeError('20GiB disk reserve reached; preserve all existing task files')


def guard():
    p = read(ROOT/'protocol.json')
    for name, digest in p['scripts'].items():
        assert sha(CODE/name) == digest, ('Frozen mid17..20 code changed', name)
    assert sha(RANDOM) == p['random_manifest_sha256']
    assert sha(CODE/'training_protocol_20261030.json') == p['training_protocol_sha256']
    assert sha(ROOT/'chunks.json') == p['chunks_sha256']
    assert sha(ROOT/'pool_ids.npy') == p['pool_ids_sha256']
    return p


def job(name, kind, argv, deps=()):
    spec = dict(kind=kind, gpus=int(kind=='gpu'), min_free_gib=20,
        depends_on=list(deps), argv=[str(PY), '-u', str(CODE/'vinci_midfocus_20261113.py')]+argv,
        monitor_stall_seconds=86400, env={
            'PLAYWRIGHT_BROWSERS_PATH':'/home/xzy/.cache/ms-playwright',
            'IMAGE_MIN_TOKEN_NUM':'64', 'IMAGE_MAX_TOKEN_NUM':'1024',
            'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
            'LD_LIBRARY_PATH':str(PY.parent.parent/'lib')+':'+os.environ.get('LD_LIBRARY_PATH','')})
    spec['monitor_progress_paths']=['focus_mid17_20_20261113/progress/*.json']
    spec['monitor_recovery']=dict(idempotent_resume=True,retry_limit=2,backoff_seconds=120,
        transient_patterns=['BrokenProcessPool','TargetClosedError','ConnectionResetError','database is locked'])
    path = RUNS/'queue'/(name+'.json')
    if path.exists():
        assert read(path) == spec
    else:
        atomic_json(path, spec)
    return name


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    if (ROOT/'protocol.json').exists():
        guard()
        return
    reserve(12)
    random = read(RANDOM)
    assert random['dataset']=='vinci' and random['records']==132884
    assert sha(SPLIT)==random['frozen_split_sha256']
    db = sqlite3.connect('file:'+str(SPLIT)+'?mode=ro', uri=True)
    groups = defaultdict(list)
    for sid, task in db.execute("SELECT id,task FROM samples WHERE dataset='vinci' "
            "AND split='train' AND training_eligible=1 ORDER BY id"):
        groups[task].append(sid)
    ids = np.asarray(sorted(i for rows in groups.values() for i in rows), dtype=np.int32)
    assert len(ids)==random['pool_records']==1328840
    assert db.execute("SELECT COUNT(*) FROM samples WHERE dataset='vinci' AND split='train' "
        "AND training_eligible=1 AND (image_count!=1 OR scal_native_supported!=1)").fetchone()[0]==0
    ids_path = ROOT/'pool_ids.npy'
    np.save(ids_path, ids)
    atomic_json(ROOT/'pool.json', dict(dataset='vinci', ids=str(ids_path)))
    chunks=[]
    for producer in range(PRODUCERS):
        # Round-robin task chunks: don't wait for all SVGs to finish before charts/web.
        queues = {task:[sid for sid in rows if sid % PRODUCERS==producer]
                  for task, rows in groups.items()}
        offset=0
        while any(offset<len(rows) for rows in queues.values()):
            for task in sorted(queues):
                block=queues[task][offset:offset+CHUNK_SIZE]
                if not block:
                    continue
                name=f'p{producer}_{len(chunks):05d}'
                chunks.append(dict(name=name, producer=producer, task=task, ids=block))
            offset+=CHUNK_SIZE
    assert sum(len(c['ids']) for c in chunks)==len(ids)
    atomic_json(ROOT/'chunks.json', chunks)
    from baselines import largest_remainder
    template=read(CODE/'training_protocol_20261030.json')
    assert template['sft']['num_train_epochs']==2
    p=dict(version='20261113-vinci-visible-focus-mid17-20-v3',
        created_at=datetime.now().astimezone().isoformat(), dataset='vinci',
        pool_records=len(ids), records_per_arm=random['records'], fraction=0.1,
        split=str(SPLIT), split_sha256=random['frozen_split_sha256'],
        pool_ids_sha256=sha(ids_path), chunks_sha256=sha(ROOT/'chunks.json'),
        random_manifest=str(RANDOM), random_manifest_sha256=sha(RANDOM),
        layers=LAYERS, layer_indexing='0-based language decoder, inclusive17..20',
        score='Arithmetic mean of separately area-normalized Focus_l for L17,L18,L19,L20',
        attention='Unmodified Qwen3-VL-8B base SDPA; BF16 projections, FP32 QK/softmax; mean heads',
        query='Last valid complete prefill token, strictly after all image tokens; no GT answer',
        focus_area=0.1, target='Original float visible-pixel relevance; tied values share area proportionally',
        valid_domain='Entire actual image rectangle; hidden/offscreen/occluded elements excluded from relevance',
        visibility='Existing retained-layout pixel-contribution renderer; mean RGB alignment<=0.01; source answers unchanged',
        human_review='Explicitly skipped by prior user instruction; no human IoU acceptance claimed',
        task_quotas=random['strata'],
        support_policy='Within each original task/modality/Scal stratum, split its fixed quota by support counts using largest remainder. Unsupported branch uses identical sha256(random42:+record_key) IDs in both arms. NA never ranks as zero.',
        support_rank_ties='sha256(random42:+record_key) ascending, then id, in both directions',
        infrastructure_policy='Retry CPU sample once; unresolved memory, disk and browser infrastructure still aborts. GPU exceptions abort chunk; no score substitution.',
        render_budget_policy='Two420s per-sample deadlines exhausted: retain row in common unsupported branch with NULL Focus and two diagnostics. Preserve full pool and exact per-task quotas; never score0. This support-policy extension is versioned separately from v2.',
        nondeterminism_policy='Two failed stability checks mean no reliable input mapping: common unsupported branch with NULL Focus and per-attempt diagnostics. Never count as score0; never relax raster thresholds.',
        supersedes=str(HOME/'res/selection_v2/focus_mid17_20_20261110/protocol.json'),
        superseded_protocol_sha256=sha(HOME/'res/selection_v2/focus_mid17_20_20261110/protocol.json'),
        training_protocol_sha256=sha(CODE/'training_protocol_20261030.json'),
        training=dict(base=template['base_model'], epochs=2, seed=42,
            reset_base_between_arms=True, copy_existing_random_sft_arguments=True),
        cpu_workers=16, render_attempt_budget_seconds=420, render_attempts=2, gpu_cap=6, disk_reserve_gib=20,
        validation_does_not_use_test=True,
        scripts={name:sha(CODE/name) for name in DEPS})
    atomic_json(ROOT/'protocol.json', p)
    for folder in ['chunks','scores','locks','progress','work','journal','diagnostics']:
        (ROOT/folder).mkdir(exist_ok=True)
    print('Frozen', len(ids), 'candidates;', len(chunks),'chunks;',random['records'],'per arm',flush=True)


_reader=None


def reader():
    global _reader
    if _reader is None:
        from native_train_data import NativeRows
        _reader=NativeRows(ROOT/'pool.json')
    return _reader


def record(sid):
    r=reader()
    meta=r.db.execute('SELECT source,row_index,record_key,task FROM samples WHERE id=?',(sid,)).fetchone()
    source,row,key,task=meta
    return r._read(source,row,'vinci'), key, task


class RenderDeadline(Exception):
    pass


def deadline(*_):
    raise RenderDeadline('reference rendering exceeded per-sample420s compute budget')


def infrastructure(exc):
    text=type(exc).__name__+':'+str(exc)
    return isinstance(exc,(RenderDeadline,MemoryError)) or any(word in text for word in
        ['Protocol error','TargetClosedError','Browser closed','ENOSPC','No space left',
         'Executable doesn\'t exist','ConnectionResetError','cannot allocate memory',
         'Non-deterministic rendering','not stable','Canvas/crop changed','Saved canvas differs'])


def unstable_mapping(exc):
    """A failed paint/crop contract makes this source unscorable, not low-Focus."""
    return isinstance(exc,ValueError) and str(exc) in {
        'Non-deterministic rendering; visibility result invalid',
        'Matplotlib rendering is not stable',
        'SVG rasterization changed after restoring XML',
        'Canvas/crop changed after hiding artist',
        'Saved canvas differs after freezing exact export crop'}


def instability_diagnostic(exc,attempt):
    result=dict(attempt=attempt+1,error=type(exc).__name__+':'+str(exc))
    if hasattr(exc,'before') and hasattr(exc,'after'):
        from visibility import raster_stability
        result['raster_stability']=raster_stability(exc.before,exc.after)
        result['before_pixels_sha256']=hashlib.sha256(exc.before.tobytes()).hexdigest()
        result['after_pixels_sha256']=hashlib.sha256(exc.after.tobytes()).hexdigest()
    return result


def render_one(sid):
    """Executed serially within each CPU process; reference uses global pyplot state."""
    reserve(1)
    from adapter import decode_image
    from focus import target_area, project_area
    from image_budget import MIN_PIXELS, MAX_PIXELS
    from render_example import render_candidate, alignment
    from source_mapping import reference_candidates
    from visibility_contract import contract
    from qwen_vl_utils.vision_process import smart_resize
    raw,key,task=record(sid)
    report=dict(id=sid,key=key,task=task,state='unsupported',reason=None)
    if task not in SUPPORTED_TASKS:
        report['reason']='renderer_not_supported_for_task'
        return report,None
    image=decode_image(raw['image'])
    inp=np.asarray(image)
    sample=dict(task=task,source_task=task,prompt=raw['user_content'],
                code=raw['assistant_content'],width=image.width,height=image.height)
    failures=[]
    for attempt in range(2):
        signal.signal(signal.SIGALRM,deadline)
        signal.alarm(420)
        try:
            with tempfile.TemporaryDirectory(prefix=f'midfocus-{sid}-',dir=ROOT/'work') as temp:
                with chdir(temp):
                    candidates=reference_candidates(sample)
                    for candidate in candidates:
                        if candidate['task'] not in SUPPORTED_TASKS:
                            continue
                        precontract=contract(candidate)
                        # Asset receipts are populated by the renderer; don't reject
                        # resolvable declared images before it can verify their cache.
                        if not precontract['verified'] and precontract['reason']!='unverified_visual_assets':
                            failures.append(precontract['reason'])
                            continue
                        try:
                            base,relevance,nodes=render_candidate(candidate,sample,inp)
                            match=alignment(inp,base)
                            verification=contract(candidate)
                            if not match['alignment_verified'] or not verification['verified']:
                                failures.append('input_alignment_or_visibility_contract_unverified')
                                continue
                            target=target_area(relevance,fraction=0.1)
                            if target is None:
                                failures.append('uninformative_or_empty_visible_relevance')
                                continue
                            h,w=smart_resize(image.height,image.width,factor=32,
                                            min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)
                            grid=(h//32,w//32)
                            projected=project_area(target,grid)
                            assert projected.sum()>0 and np.all((projected>=0)&(projected<=1+1e-12))
                            report.update(state='supported',reason=None,grid=list(grid),
                                alignment_error=match['mean_rgb_error'],
                                target_area_fraction=float(target.mean()),
                                visible_elements=sum(n['visible'] for n in nodes),
                                excluded_elements=sum(not n['visible'] for n in nodes),
                                source_reference=candidate['provenance'],
                                source_code_sha256=hashlib.sha256(candidate['code'].encode()).hexdigest())
                            return report,projected
                        except Exception as exc:
                            if infrastructure(exc) or unstable_mapping(exc):
                                raise
                            failures.append(type(exc).__name__+':'+str(exc)[:300])
            report['reason']='; '.join(dict.fromkeys(failures))[-1500:] or 'no_supported_reference'
            return report,None
        except Exception as exc:
            if isinstance(exc,RenderDeadline):
                report.setdefault('render_budget_attempts',[]).append(instability_diagnostic(exc,attempt))
                if attempt==1:
                    report['reason']='render_compute_budget_exhausted_after_two_attempts'
                    return report,None
                continue
            if unstable_mapping(exc):
                report.setdefault('stability_attempts',[]).append(instability_diagnostic(exc,attempt))
                if attempt==1:
                    report['reason']='unstable_input_mapping_after_two_attempts'
                    return report,None
                continue
            if attempt==1 or not infrastructure(exc):
                raise
            failures.append('retry:'+type(exc).__name__)
        finally:
            signal.alarm(0)


def chunk_paths(name):
    return ROOT/'chunks'/(name+'.json'),ROOT/'chunks'/(name+'.npz'),ROOT/'scores'/(name+'.json')


def score_job(name):
    return job('810_midfocus_r3_score_'+name,'gpu',['score','--chunk',name])


def render_producer(producer):
    guard()
    chunks=[c for c in read(ROOT/'chunks.json') if c['producer']==producer]
    gpu_jobs=[]
    seen=Counter()
    journal=sqlite3.connect(ROOT/'journal'/f'producer{producer}.sqlite')
    journal.execute('PRAGMA journal_mode=WAL')
    journal.execute('CREATE TABLE IF NOT EXISTS completed(id INTEGER PRIMARY KEY, report TEXT NOT NULL, target BLOB)')
    journal.commit()
    # Two independent CPU producers, eight single-thread workers each. CUDA remains disabled.
    import multiprocessing
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        for chunk in chunks:
            reserve(2)
            meta_path,masks_path,score_path=chunk_paths(chunk['name'])
            if meta_path.exists():
                metadata=read(meta_path)
                assert metadata['ids']==chunk['ids'] and metadata['protocol_sha256']==sha(ROOT/'protocol.json')
                assert sha(masks_path)==metadata['masks_sha256']
            else:
                start=time.time()
                cached={}
                for sid in chunk['ids']:
                    saved=journal.execute('SELECT report,target FROM completed WHERE id=?',(sid,)).fetchone()
                    if saved:
                        report=json.loads(saved[0])
                        target=None if saved[1] is None else np.load(io.BytesIO(saved[1]),allow_pickle=False)
                        cached[sid]=(report,target)
                futures={pool.submit(render_one,sid):sid for sid in chunk['ids'] if sid not in cached}
                for future in as_completed(futures):
                    sid=futures[future]
                    try:
                        report,target=future.result()
                    except BaseException as exc:
                        journal.commit()
                        atomic_json(ROOT/'progress'/f'failure{producer}.json',dict(state='failed',
                            sample_id=sid,chunk=chunk['name'],error=type(exc).__name__+':'+str(exc),
                            cached_rows_in_chunk=len(cached),timestamp=time.time()))
                        raise
                    cached[sid]=(report,target)
                    data=None
                    if target is not None:
                        buf=io.BytesIO();np.save(buf,target,allow_pickle=False);data=buf.getvalue()
                    journal.execute('INSERT OR REPLACE INTO completed VALUES(?,?,?)',
                                    (sid,json.dumps(report,ensure_ascii=False),data))
                    journal.commit()
                    if len(cached)%16==0 or len(cached)==len(chunk['ids']):
                        atomic_json(ROOT/'progress'/f'current{producer}.json',dict(state='running',
                            completed_chunks_rows=sum(seen.values()),chunk=chunk['name'],
                            completed_rows_in_chunk=len(cached),chunk_rows=len(chunk['ids']),timestamp=time.time()))
                outputs=[cached[sid] for sid in chunk['ids']]
                reports=[row for row,target in outputs]
                masks={str(row['id']):target for row,target in outputs if target is not None}
                temporary=masks_path.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream,**masks)
                temporary.replace(masks_path)
                metadata=dict(name=chunk['name'],ids=chunk['ids'],rows=reports,
                    masks_sha256=sha(masks_path),protocol_sha256=sha(ROOT/'protocol.json'),
                    elapsed_seconds=time.time()-start)
                atomic_json(meta_path,metadata)
                journal.executemany('DELETE FROM completed WHERE id=?',((sid,) for sid in chunk['ids']))
                journal.commit()
                print('rendered_chunk',chunk['name'],len(reports),Counter(r['state'] for r in reports),
                      'seconds',round(metadata['elapsed_seconds'],1),flush=True)
            seen.update(r['state'] for r in metadata['rows'])
            if any(r['state']=='supported' for r in metadata['rows']):
                gpu_jobs.append(score_job(chunk['name']))
            else:
                atomic_json(score_path,dict(state='completed',name=chunk['name'],rows=[],
                    metadata_sha256=sha(meta_path),protocol_sha256=sha(ROOT/'protocol.json')))
            atomic_json(ROOT/'progress'/f'render{producer}.json',dict(state='running',
                rows=sum(seen.values()),counts=dict(seen),last_chunk=chunk['name'],gpu_jobs=len(gpu_jobs)))
    atomic_json(ROOT/'progress'/f'render{producer}.json',dict(state='completed',rows=sum(seen.values()),
        counts=dict(seen),gpu_jobs=gpu_jobs))
    job(f'820_midfocus_r3_verify_producer{producer}','cpu',['verify','--producer',str(producer)],
        deps=[f'800_midfocus_r3_render{producer}']+gpu_jobs)


def score_chunk(model,processor,chunk):
    import torch
    from adapter import canonical_prefill
    from attention import QueryAttention
    from focus import image_mapping,layer_focus
    from image_budget import verify
    metadata_path,masks_path,output_path=chunk_paths(chunk)
    metadata=read(metadata_path)
    assert metadata['protocol_sha256']==sha(ROOT/'protocol.json')
    assert sha(masks_path)==metadata['masks_sha256']
    results=[]
    with np.load(masks_path) as masks:
        for row in metadata['rows']:
            if row['state']!='supported':
                continue
            reserve()
            raw,key,task=record(row['id'])
            assert key==row['key'] and task==row['task']
            conversation,images,_=canonical_prefill(raw,'vinci')
            assert len(images)==1
            text=processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=images,return_tensors='pt')
            verify(inputs)
            assert inputs['input_ids'].shape[1]<=32768
            ids=inputs['input_ids'][0].numpy()
            maps=image_mapping(ids,inputs['image_grid_thw'].numpy(),model.config.image_token_id,
                model.config.vision_config.spatial_merge_size,
                inputs['mm_token_type_ids'][0].numpy() if 'mm_token_type_ids' in inputs else None)
            assert len(maps)==1 and tuple(maps[0]['grid'])==tuple(row['grid'])
            positions=maps[0]['positions'].tolist()
            query=int(inputs['attention_mask'][0].nonzero()[-1])
            assert query>max(positions)
            collector=QueryAttention([query],positions).attach(model,layers=LAYERS)
            try:
                with torch.inference_mode():
                    model(**inputs.to('cuda'),use_cache=False,logits_to_keep=1)
            finally:
                collector.close()
            attention=np.stack([collector.rows[i][0].numpy() for i in LAYERS])
            target=masks[str(row['id'])]
            values=layer_focus(attention,np.ones_like(target),target)
            # Invalid attention is unresolved, not silently moved into the random branch.
            assert values is not None and np.isfinite(values).all() and len(values)==4
            results.append(dict(id=row['id'],key=key,task=task,layer_focus=values.tolist(),
                focus=float(values.mean()),query=query,query_decoded=processor.tokenizer.decode([int(ids[query])]),
                sequence_length=len(ids),grid=row['grid']))
    assert len(results)==sum(r['state']=='supported' for r in metadata['rows'])
    atomic_json(output_path,dict(state='completed',name=chunk,rows=results,
        metadata_sha256=sha(metadata_path),protocol_sha256=sha(ROOT/'protocol.json')))
    print('scored_chunk',chunk,len(results),flush=True)


def score(first):
    guard()
    if chunk_paths(first)[2].exists():
        return
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from image_budget import configure
    model=None
    processor=None
    candidates=[first]+[p.stem for p in sorted((ROOT/'chunks').glob('*.json')) if p.stem!=first]
    for name in candidates:
        if chunk_paths(name)[2].exists():
            continue
        with (ROOT/'locks'/(name+'.lock')).open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                # The requested chunk must complete before this job succeeds.
                if name==first:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                else:
                    continue
            if chunk_paths(name)[2].exists():
                continue
            meta=read(chunk_paths(name)[0])
            if not any(r['state']=='supported' for r in meta['rows']):
                continue  # Producer will publish this zero-GPU completion.
            if model is None:
                assert torch.cuda.is_available()
                model=Qwen3VLForConditionalGeneration.from_pretrained(
                    '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',dtype=torch.bfloat16,
                    device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
                processor=configure(AutoProcessor.from_pretrained(
                    '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True))
            score_chunk(model,processor,name)


def verify_producer(producer):
    guard()
    counts=Counter()
    for chunk in read(ROOT/'chunks.json'):
        if chunk['producer']!=producer:
            continue
        meta_path,masks_path,score_path=chunk_paths(chunk['name'])
        meta,scored=read(meta_path),read(score_path)
        assert meta['ids']==chunk['ids']
        assert sha(masks_path)==meta['masks_sha256']
        assert scored['state']=='completed' and scored['metadata_sha256']==sha(meta_path)
        assert scored['protocol_sha256']==sha(ROOT/'protocol.json')
        supported={r['id'] for r in meta['rows'] if r['state']=='supported'}
        assert supported=={r['id'] for r in scored['rows']}
        counts.update(r['state'] for r in meta['rows'])
    atomic_json(ROOT/'progress'/f'verified{producer}.json',dict(state='passed',counts=dict(counts)))


def rank_key(key):
    return hashlib.sha256(('random42:'+key).encode()).hexdigest()


def choose(strata,budget,rows,scores):
    """Pure selection: fixed task quotas, proportional support split, shared NA IDs."""
    from baselines import largest_remainder
    selected={'top':[],'bottom':[]}
    summary=[]
    for stratum in strata:
        task=stratum['task']
        rr=rows[task]
        assert len(rr)==stratum['pool']
        supported=[r for r in rr if r['id'] in scores]
        unsupported=[r for r in rr if r['id'] not in scores]
        counts={'supported':len(supported),'unsupported':len(unsupported)}
        quotas=largest_remainder(counts,stratum['selected'])
        common=sorted(unsupported,key=lambda r:(rank_key(r['key']),r['id']))[:quotas['unsupported']]
        for arm,reverse in [('top',True),('bottom',False)]:
            ranked=sorted(supported,key=lambda r:((-1 if reverse else 1)*scores[r['id']],rank_key(r['key']),r['id']))
            selected[arm].extend(r['id'] for r in ranked[:quotas['supported']])
            selected[arm].extend(r['id'] for r in common)
        summary.append(dict(task=task,pool=len(rr),supported=len(supported),unsupported=len(unsupported),
            selected_supported=quotas['supported'],selected_common=quotas['unsupported'],
            common_ids_sha256=hashlib.sha256(np.asarray(sorted(r['id'] for r in common),dtype=np.int32).tobytes()).hexdigest()))
    assert all(len(ids)==len(set(ids))==budget for ids in selected.values())
    return {arm:np.asarray(sorted(ids),dtype=np.int32) for arm,ids in selected.items()},summary


def select():
    p=guard()
    for producer in range(PRODUCERS):
        assert read(ROOT/'progress'/f'verified{producer}.json')['state']=='passed'
    rows=defaultdict(list)
    scores={}
    reasons=Counter()
    for chunk in read(ROOT/'chunks.json'):
        meta_path,_,score_path=chunk_paths(chunk['name'])
        meta,scored=read(meta_path),read(score_path)
        for row in meta['rows']:
            rows[row['task']].append(row)
            if row['state']!='supported':
                reasons[row['reason']]+=1
        for row in scored['rows']:
            assert row['id'] not in scores and np.isfinite(row['focus'])
            assert np.isclose(row['focus'],np.mean(row['layer_focus']),rtol=0,atol=1e-12)
            scores[row['id']]=row['focus']
    actual={r['id'] for rr in rows.values() for r in rr}
    assert len(actual)==p['pool_records'] and actual==set(np.load(ROOT/'pool_ids.npy').tolist())
    chosen,summary=choose(p['task_quotas'],p['records_per_arm'],rows,scores)
    assert len(scores)>0, 'No real Focus scores: do not launch two mislabeled random trainings'
    overlap=set(chosen['top'].tolist())&set(chosen['bottom'].tolist())
    atomic_json(ROOT/'selection_summary.json',dict(state='completed',pool_records=len(actual),
        supported_records=len(scores),unsupported_records=len(actual)-len(scores),
        per_arm_records=p['records_per_arm'],strata=summary,top_bottom_overlap=len(overlap),
        unsupported_reasons=dict(reasons),protocol_sha256=sha(ROOT/'protocol.json')))
    for arm,ids in chosen.items():
        ids_path=MANIFESTS/f'vinci_focus_{arm}_mid17_20_ids.npy'
        np.save(ids_path,ids)
        manifest=dict(dataset='vinci',method=f'Visible-Focus-{arm.title()}-L17-20-Controlled-10pct',
            arm=arm,fraction=0.1,records=len(ids),pool_records=p['pool_records'],
            ids=str(ids_path),ids_sha256=sha(ids_path),split=str(SPLIT),
            frozen_split_sha256=p['split_sha256'],seed=42,epochs=2,layers=LAYERS,
            output_dir=str(HOME/f'res/selection_v2/training/vinci_focus_{arm}_mid17_20_seed42_20261113'),
            training_protocol=str(CODE/'training_protocol_20261030.json'),
            resource_policy=str(CODE/'resource_policy.json'),selection_protocol=str(ROOT/'protocol.json'),
            selection_protocol_sha256=sha(ROOT/'protocol.json'),
            selection_summary=str(ROOT/'selection_summary.json'),selection_summary_sha256=sha(ROOT/'selection_summary.json'),
            no_source_answers_rewritten=True,human_review_skipped_by_user=True,
            task_quotas=p['task_quotas'])
        atomic_json(MANIFESTS/f'vinci_focus_{arm}_mid17_20.json',manifest)
    print('Selected',p['records_per_arm'],'per arm; supported',len(scores),'overlap',len(overlap),flush=True)


def validate_training():
    guard()
    from image_budget import configure_training_environment
    from native_train_data import NativeRows,EncodedRows
    configure_training_environment()
    from swift.model import get_model_processor
    from swift.template import get_template
    _,processor=get_model_processor('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',
        model_type='qwen3_vl',load_model=False,download_model=False)
    template=get_template(processor,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise')
    template.set_mode('train')
    checked=[]
    for arm in ['top','bottom']:
        path=MANIFESTS/f'vinci_focus_{arm}_mid17_20.json'
        rows=NativeRows(path)
        db=rows.db
        db.execute('CREATE TEMP TABLE selected(id INTEGER PRIMARY KEY)')
        db.executemany('INSERT INTO selected VALUES(?)',((int(i),) for i in rows.ids))
        assert db.execute("SELECT COUNT(*) FROM samples s JOIN selected i ON s.id=i.id WHERE s.dataset='vinci' AND s.split='train' AND s.training_eligible=1").fetchone()[0]==132884
        counts=dict(db.execute('SELECT s.task,COUNT(*) FROM samples s JOIN selected i ON s.id=i.id GROUP BY s.task'))
        assert all(counts.get(q['task'],0)==q['selected'] for q in read(RANDOM)['strata'])
        keys={int(rows.ids[0]),int(rows.ids[-1])}
        keys.update(sid for sid, in db.execute('SELECT MIN(s.id) FROM samples s JOIN selected i ON s.id=i.id GROUP BY s.task,s.image_count'))
        keys.add(db.execute('SELECT s.id FROM samples s JOIN selected i ON s.id=i.id ORDER BY s.full_tokens DESC LIMIT 1').fetchone()[0])
        encoded=EncodedRows(rows,template)
        for sid in sorted(keys):
            index=int(np.searchsorted(rows.ids,sid))
            assert int(rows.ids[index])==sid
            item=encoded[index]
            checked.append(dict(arm=arm,id=sid,tokens=len(item['input_ids'])))
        rows.db.close()
    atomic_json(MANIFESTS/'native_loader_validation.json',dict(state='passed',examples=checked,
        full_pool_and_quotas_verified=True,training_protocol_sha256=sha(CODE/'training_protocol_20261030.json'),
        selection_protocol_sha256=sha(ROOT/'protocol.json'),scripts={name:sha(CODE/name) for name in DEPS},
        manifests={arm:sha(MANIFESTS/f'vinci_focus_{arm}_mid17_20.json') for arm in ['top','bottom']}))
    print('Both native training manifests validated',flush=True)


def launch():
    guard()
    for producer in range(PRODUCERS):
        job(f'800_midfocus_r3_render{producer}','cpu',['render','--producer',str(producer)])
    job('830_midfocus_r3_select','cpu',['select'],
        [f'820_midfocus_r3_verify_producer{i}' for i in range(PRODUCERS)])
    job('840_midfocus_r3_validate_training','cpu',['validate'],['830_midfocus_r3_select'])
    for arm in ['top','bottom']:
        path=RUNS/'queue'/f'850_train_vinci_focus_r2_{arm}_mid17_20.json'
        spec=dict(kind='gpu',gpus=1,min_free_gib=20,depends_on=['840_midfocus_r3_validate_training'],
            argv=[str(PY),'-u',str(CODE/'train_midfocus_20261113.py'),'--manifest',
                  str(MANIFESTS/f'vinci_focus_{arm}_mid17_20.json')],
            monitor_stall_seconds=43200,env={'IMAGE_MIN_TOKEN_NUM':'64','IMAGE_MAX_TOKEN_NUM':'1024'})
        if path.exists():
            assert read(path)==spec
        else:
            atomic_json(path,spec)
    atomic_json(ROOT/'launch.json',dict(state='submitted',submitted_at=datetime.now().astimezone().isoformat(),
        pipeline='CPU render producers -> GPU score ready chunks -> support freeze/select -> CPU native validation -> two GPU LoRA SFT jobs',
        train_jobs=[f'850_train_vinci_focus_r2_{arm}_mid17_20' for arm in ['top','bottom']],
        only_idle_4090=True,max_gpus=6,disk_reserve_gib=20))
    print('CPU producers and dependent Focus scoring/selection/SFT submitted',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','render','score','verify','select','validate','launch'])
    ap.add_argument('--producer',type=int,choices=range(PRODUCERS))
    ap.add_argument('--chunk')
    args=ap.parse_args()
    if args.mode=='render':render_producer(args.producer)
    elif args.mode=='score':score(args.chunk)
    elif args.mode=='verify':verify_producer(args.producer)
    elif args.mode=='validate':validate_training()
    else:globals()[args.mode]()


if __name__=='__main__':
    main()
