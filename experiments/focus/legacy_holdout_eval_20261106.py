"""Frozen expE/expG holdouts, final-checkpoint evaluation, separate CPU/GPU jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time

from runtime import atomic_json, disk_reserve_gib

HOME = Path('/storage/zjs')
ROOT = HOME/'res/selection_v2/evaluation/legacy_holdout_20261106'
LEGACY = HOME/'code/eval_infer'
BASE = HOME/'modelhub/Qwen3-VL-8B-Instruct'
PY = HOME/'environ/conda-envs/ms-swift-env/bin/python'
BENCHES = {'chart': ('holdout200', 'samples.jsonl', '.py', 2048),
           'html': ('holdout400', 'samples_html.jsonl', '.html', 8192)}
HISTORY = [('expG_midfocus', 'expG 中层焦点 L12–24'),
           ('expE_focus_top_final', 'focus-top（原全层平均）'),
           ('expE_random', 'random（旧实验）'),
           ('expE_focus_bottom', 'focus-bottom（旧实验）'),
           ('expE_prism_final', 'PRISM（旧实验）'),
           ('qwen3vlbase', 'Qwen3-VL-8B base（历史输出）')]
RUNS = {d: f'{d}_random10_seed42_final' for d in ['vinci', 'janus']}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def reserve(extra=0):
    if shutil.disk_usage(ROOT).free < (disk_reserve_gib()+extra)*2**30:
        raise RuntimeError('20GiB disk reserve: stop, preserve all task files')


def protocol():
    p = read(ROOT/'protocol.json')
    for bench, spec in p['benchmarks'].items():
        assert sha(spec['manifest']) == spec['manifest_sha256']
    for path, digest in p['metric_scripts'].items():
        assert sha(path) == digest, f'Frozen metric implementation changed: {path}'
    assert sha(__file__) == p['runner_sha256'], 'Frozen evaluation runner changed'
    return p


def samples(bench):
    spec = protocol()['benchmarks'][bench]
    rows = [json.loads(line) for line in Path(spec['manifest']).read_text().splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == 200
    return rows


def result_dir(stage, bench, dataset):
    p = ROOT/stage/bench/RUNS[dataset]
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    reserve()
    if (ROOT/'protocol.json').exists():
        protocol()
        print('Frozen protocol already validated', flush=True)
        return
    specs = {}
    for bench, (folder, name, suffix, cap) in BENCHES.items():
        source = HOME/'res'/folder
        dest = ROOT/'inputs'/bench
        dest.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(s) for s in (source/name).read_text().splitlines()]
        assert len(rows) == len({r['id'] for r in rows}) == 200
        shutil.copyfile(source/name, dest/name)
        images = {}
        for row in rows:
            path = source/'images'/(row['id']+'.png')
            images[row['id']] = {'path': str(path), 'sha256': sha(path)}
        historical = {}
        for tag, label in HISTORY:
            path = source/'metrics'/(tag+'.json')
            old = read(path)
            assert len(old) == 200 and {r['id'] for r in old} == {r['id'] for r in rows}
            snapshot = ROOT/'historical'/bench/(tag+'.json')
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, snapshot)
            historical[tag] = {'label': label, 'snapshot': str(snapshot), 'sha256': sha(path)}
        specs[bench] = {'manifest': str(dest/name), 'manifest_sha256': sha(dest/name),
            'source_manifest': str(source/name), 'images': images, 'n': 200,
            'max_new_tokens': cap, 'suffix': suffix, 'historical': historical}
    scripts = ['treebleu.py', 'treebleu_html.py', 'render_chart.py', 'screenshot_batch.py',
               'infer_holdout.py', 'infer_holdout400_html.py', 'compute_holdout_metrics.py',
               'compute_holdout400_html_metrics.py']
    atomic_json(ROOT/'protocol.json', {'state': 'frozen',
        'frozen_at': datetime.now().astimezone().isoformat(), 'benchmarks': specs,
        'base': str(BASE), 'temperature': 0.0, 'max_model_len': 12288,
        'dtype': 'bfloat16', 'backend': 'vllm', 'merge_adapter_before_inference': True,
        'engine_resource_settings': {'max_num_seqs': 32, 'gpu_memory_utilization': 0.90},
        'image_preprocessing': 'base processor default, matching historical merge; no training1024-token override',
        'clip': 'OpenAI CLIP ViT-B/32, CUDA encode_image cosine, original image vs rendered output',
        'html_render': 'original screenshot_batch.py:1280x800,full_page,animations disabled',
        'chart_render': 'original render_chart.py:Agg,last active figure,tight,dpi100',
        'primary_table': 'historical available-score means; metric denominators disclosed',
        'secondary_table': 'fixed200 denominator; render failure or missing metric=0',
        'no_test_based_checkpoint_selection': True,
        'notes': ['Only final two-epoch adapters; no best-test-checkpoint search',
            'Old and new data pools/budgets differ; comparison is descriptive, not isolated method attribution',
            'Historical outputs are preserved; browser/live resource changes can affect rendering',
            'Old holdouts originated from Vinci training corpus; audit actual selected train IDs/groups separately'],
        'metric_scripts': {str(LEGACY/s): sha(LEGACY/s) for s in scripts},
        'runner_sha256': sha(__file__)})
    report()
    print('Frozen original Chart200 + HTML200, historical rows and scripts', flush=True)


def audit():
    import numpy as np
    from native_train_data import NativeRows, SPLIT
    p = protocol()
    db = sqlite3.connect('file:'+str(SPLIT)+'?mode=ro&immutable=1', uri=True)
    db.row_factory = sqlite3.Row
    manifests = {d: HOME/f'data/manifests/training_10pct_20261101/{d}_random10.json' for d in RUNS}
    chosen = {d: set(map(int, np.load(read(m)['ids']))) for d, m in manifests.items()}
    native = NativeRows(manifests['vinci'])
    targets = []
    for bench, (folder, _, _, _) in BENCHES.items():
        meta = read(HOME/'res'/folder/'selection_meta.json')
        coords = {s['id']: s for s in meta['samples']}
        for row in samples(bench):
            coord = coords[row['id']]
            key = f"vinci:data-{coord['shard']:05d}-of-00160:{coord['row']}"
            record = db.execute('SELECT * FROM samples WHERE record_key=?', (key,)).fetchone()
            assert record is not None, key
            actual = native._read(record['source'], record['row_index'], 'vinci')
            assert actual['user_content'] == row['user_content']
            assert actual['assistant_content'] == row['assistant_content']
            targets.append({'bench': bench, 'id': row['id'], 'native_id': record['id'],
                'record_key': key, 'group_id': record['group_id'], 'split': record['split'],
                'direct_selected': {d: record['id'] in ids for d, ids in chosen.items()}})
    groups = {r['group_id'] for r in targets}
    overlaps = {g: {d: [] for d in RUNS} for g in groups}
    # One sequential scan, not hundreds of unindexed group queries.
    for rid, group in db.execute('SELECT id,group_id FROM samples'):
        if group in groups:
            for dataset in RUNS:
                if rid in chosen[dataset]:
                    overlaps[group][dataset].append(rid)
    for row in targets:
        row['selected_group_matches'] = overlaps[row['group_id']]
    summary = {}
    for bench in BENCHES:
        rr = [r for r in targets if r['bench'] == bench]
        summary[bench] = {'n': len(rr), 'split_counts': dict(Counter(r['split'] for r in rr)),
            'direct_selected': {d: sum(r['direct_selected'][d] for r in rr) for d in RUNS},
            'selected_group_overlap': {d: sum(bool(r['selected_group_matches'][d]) for r in rr) for d in RUNS}}
    atomic_json(ROOT/'training_overlap_audit.json', {'state': 'completed', 'summary': summary,
        'rows': targets, 'scope': 'exact native content + frozen observed identity groups; not all possible semantic duplicates',
        'policy': 'Keep exactly original400 rows; mark overlaps and add common-unseen diagnostic, never relabel as clean independent test',
        'training_manifest_sha256': {d: sha(m) for d, m in manifests.items()}})
    print(json.dumps(summary), flush=True)


def merge(dataset):
    protocol()
    train = HOME/f'res/selection_v2/training/{dataset}_random10_seed42_20261101'
    assert read(train/'execution_status.json')['state'] == 'completed'
    latest = read(train/'latest_checkpoint.json')
    checkpoint = Path(latest['directory'])
    state = read(checkpoint/'trainer_state.json')
    assert state['epoch'] >= 2 and state['global_step'] == {'vinci':16612,'janus':8764}[dataset]
    assert all((checkpoint/f).exists() for f in ['adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth'])
    provenance = {'adapter': str(checkpoint), 'adapter_sha256': sha(checkpoint/'adapter_model.safetensors'),
        'adapter_config_sha256': sha(checkpoint/'adapter_config.json'), 'global_step': state['global_step'],
        'training_manifest': str(HOME/f'data/manifests/training_10pct_20261101/{dataset}_random10.json')}
    dest = ROOT/'models'/RUNS[dataset]
    marker = dest/'merge_complete.json'
    if marker.exists():
        assert read(marker)['provenance'] == provenance
        return
    reserve(19)
    import torch
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from peft import PeftModel
    model = Qwen3VLForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16, device_map='cpu')
    model = PeftModel.from_pretrained(model, checkpoint).merge_and_unload(safe_merge=True)
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest, safe_serialization=True, max_shard_size='2GB')
    Qwen3VLProcessor.from_pretrained(BASE).save_pretrained(dest)
    for filename in ['vocab.json','merges.txt','tokenizer.json','generation_config.json']:
        if (BASE/filename).exists() and not (dest/filename).exists():
            shutil.copyfile(BASE/filename, dest/filename)
    index = read(dest/'model.safetensors.index.json')
    assert all((dest/f).exists() for f in set(index['weight_map'].values()))
    reserve()
    atomic_json(marker, {'state': 'completed', 'provenance': provenance,
        'processor_config_sha256': sha(dest/'processor_config.json'),
        'weight_files': {f:(dest/f).stat().st_size for f in sorted(set(index['weight_map'].values()))}})
    print('Merged final checkpoint:', dataset, checkpoint, flush=True)


def generate(dataset):
    p = protocol()
    reserve()
    model = ROOT/'models'/RUNS[dataset]
    merged = read(model/'merge_complete.json')
    os.environ['VLLM_USE_FLASHINFER_SAMPLER'] = '0'
    from PIL import Image
    import vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(model), dtype='bfloat16', max_model_len=12288,
        gpu_memory_utilization=0.90, max_num_seqs=32, limit_mm_per_prompt={'image':1})
    tok = llm.get_tokenizer()
    for bench, spec in p['benchmarks'].items():
        dest = result_dir('predictions', bench, dataset)
        provenance = {'protocol_sha256': sha(ROOT/'protocol.json'),
            'adapter_sha256': merged['provenance']['adapter_sha256'], 'backend': 'vllm',
            'vllm_version': vllm.__version__, 'max_new_tokens': spec['max_new_tokens']}
        pending = []
        for row in samples(bench):
            path = dest/(row['id']+'.json')
            if path.exists():
                saved = read(path)
                assert saved['provenance'] == provenance
                assert sha(dest/(row['id']+spec['suffix'])) == saved['code_sha256']
            else:
                pending.append(row)
        for start in range(0, len(pending), 16):
            reserve()
            batch = pending[start:start+16]
            requests = []
            for row in batch:
                im = spec['images'][row['id']]
                assert sha(im['path']) == im['sha256']
                image = Image.open(im['path']).convert('RGB')
                prompt = re.sub(r'^\s*<image>\s*\n?', '', row['user_content'])
                text = tok.apply_chat_template([{'role':'user','content':[
                    {'type':'image'}, {'type':'text','text':prompt}]}],
                    tokenize=False, add_generation_prompt=True)
                requests.append({'prompt':text, 'multi_modal_data':{'image':image}})
            outputs = llm.generate(requests, SamplingParams(temperature=0.0, max_tokens=spec['max_new_tokens']))
            assert len(outputs) == len(batch)
            for row, output in zip(batch, outputs):
                generated = output.outputs[0]
                response = generated.text.strip()
                language = 'python' if bench == 'chart' else 'html'
                match = re.search(r'```(?:'+language+r')?\s*(.*?)```', response, re.DOTALL)
                code = match.group(1).strip() if match else response
                path = dest/(row['id']+spec['suffix'])
                path.write_text(code)
                (dest/(row['id']+'.raw')).write_text(response)
                atomic_json(dest/(row['id']+'.json'), {'id':row['id'],
                    'provenance':provenance, 'code_sha256':sha(path),
                    'finish_reason':generated.finish_reason, 'stop_reason':generated.stop_reason,
                    'generated_tokens':len(generated.token_ids), 'prompt_tokens':len(output.prompt_token_ids),
                    'truncated':generated.finish_reason=='length'})
            atomic_json(dest/'progress.json', {'completed':sum((dest/(r['id']+'.json')).exists() for r in samples(bench)), 'total':200})
            print('Generated', dataset, bench, start+len(batch), '/', len(pending), flush=True)
        atomic_json(dest/'generation_complete.json', {'state':'completed','n':200,'provenance':provenance})


def render(dataset, bench):
    p = protocol()
    spec = p['benchmarks'][bench]
    src = result_dir('predictions', bench, dataset)
    assert read(src/'generation_complete.json')['n'] == 200
    dest = result_dir('rendered', bench, dataset)
    sys.path.insert(0, str(LEGACY))
    sys.setrecursionlimit(200000)
    from treebleu import tokenize, treebleu
    from treebleu_html import html_treebleu
    rows = samples(bench)
    if bench == 'html':
        def chunk(k):
            todo = rows[k::4]
            jobs = dest/f'chunk_{k}.list'
            jobs.write_text(''.join(f"{src/(r['id']+'.html')}\t{dest/(r['id']+'.png')}\n" for r in todo))
            with (dest/f'chunk_{k}.log').open('w') as log:
                done = subprocess.run([str(PY),str(LEGACY/'screenshot_batch.py'),'--list',str(jobs)],
                    stdout=log,stderr=subprocess.STDOUT,cwd=dest,timeout=1600)
            if done.returncode:
                raise RuntimeError('HTML browser infrastructure failed; inspect chunk log')
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(chunk, range(4)))
    def one(row):
        reserve()
        sid = row['id']
        code = src/(sid+spec['suffix'])
        png = dest/(sid+'.png')
        state_path = dest/(sid+'.render.json')
        if state_path.exists():
            saved = read(state_path)
            assert saved['code_sha256'] == sha(code)
            return saved
        ok = png.exists() if bench=='html' else False
        error = None
        if bench == 'chart':
            work = ROOT/'work'/RUNS[dataset]/sid
            work.mkdir(parents=True,exist_ok=True)
            try:
                run = subprocess.run([str(PY),str(LEGACY/'render_chart.py'),str(code),str(png)],
                    capture_output=True,text=True,timeout=120,cwd=work)
                ok = run.returncode==0 and png.exists()
                error = (run.stdout+'\n'+run.stderr)[-4000:] if not ok else None
            except subprocess.TimeoutExpired:
                ok,error = False,'render_timeout120s'
        if ok:
            from PIL import Image
            with Image.open(png) as im:
                im.verify()
        metric_error = None
        try:
            generated = code.read_text()
            if bench=='chart':
                gt,pr = tokenize(row['assistant_content']),tokenize(generated)
                tb = treebleu(gt,pr) if pr else 0.0
            else:
                tb = html_treebleu(row['assistant_content'],generated)
        except RecursionError:
            tb,metric_error = None,'RecursionError (historical missing-score convention)'
        out = {'id':sid,'treebleu':tb,'clip':None,'render':'ok' if ok else 'fail',
            'render_error':error,'metric_error':metric_error,'image':str(png) if ok else None,
            'code_sha256':sha(code),'generation':read(src/(sid+'.json'))}
        atomic_json(state_path,out)
        print('Rendered',dataset,bench,sid,out['render'],flush=True)
        return out
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one,rows))
    atomic_json(dest/'render_complete.json', {'state':'completed','rows':results,'n':len(results),
        'render_ok':sum(r['render']=='ok' for r in results)})


def clip_scores(dataset):
    p = protocol()
    reserve()
    import torch
    import clip
    from PIL import Image
    assert torch.cuda.is_available()
    model, preprocess = clip.load('ViT-B/32',device='cuda')
    model.eval()
    @torch.inference_mode()
    def embed(path):
        return model.encode_image(preprocess(Image.open(path).convert('RGB')).unsqueeze(0).cuda())
    for bench,spec in p['benchmarks'].items():
        rendered = read(result_dir('rendered',bench,dataset)/'render_complete.json')
        assert rendered['n'] == 200
        rows = []
        for row in rendered['rows']:
            reserve()
            if row['render']=='ok':
                ref = spec['images'][row['id']]
                assert sha(ref['path']) == ref['sha256']
                # CLIP/image load failures are infrastructure failures, not model zeroes.
                row['clip'] = float(torch.cosine_similarity(embed(row['image']),embed(ref['path'])).item())
                assert torch.isfinite(torch.tensor(row['clip']))
            rows.append(row)
        path = ROOT/'metrics'/bench/(RUNS[dataset]+'.json')
        atomic_json(path,rows)
        print('Scored',dataset,bench,len(rows),flush=True)


def report():
    p = protocol()
    audit_path = ROOT/'training_overlap_audit.json'
    audited = read(audit_path) if audit_path.exists() else None
    arms = HISTORY+[(RUNS[d],f'{d.title()} Random10%（本轮最终LoRA）') for d in ['vinci','janus']]
    tables = {}
    means = {}
    for strict in [False,True]:
        table=[]
        for tag,label in arms:
            entry={'tag':tag,'label':label}
            for bench,spec in p['benchmarks'].items():
                if tag in spec['historical']:
                    hist=spec['historical'][tag]
                    assert sha(hist['snapshot'])==hist['sha256']
                    path=Path(hist['snapshot'])
                else:
                    path=ROOT/'metrics'/bench/(tag+'.json')
                if not path.exists():
                    entry[bench]=None
                    continue
                rr=read(path)
                assert len(rr)==200 and {r['id'] for r in rr}=={s['id'] for s in samples(bench)}
                scores={}
                for metric in ['treebleu','clip']:
                    values=[(float(r[metric]) if r.get(metric) is not None else None) for r in rr]
                    available=[v for v in values if v is not None]
                    scores[metric]=(sum((v or 0.0) if r.get('render')=='ok' else 0.0
                        for r,v in zip(rr,values))/200 if strict else sum(available)/len(available) if available else None)
                    scores[metric+'_n']=len(available)
                scores['render_ok']=sum(r.get('render')=='ok' for r in rr)
                scores['n']=200
                scores['truncated']=sum(bool(r.get('generation',{}).get('truncated')) for r in rr) if tag in RUNS.values() else None
                entry[bench]=scores
                means[(strict,tag,bench)]=scores
            table.append(entry)
        tables['fixed_denominator_zero_failures' if strict else 'historical_available_scores']=table
    md=['# Janus / Vinci 10%最终LoRA：与expE/expG统一评测','',
        '更新时间：'+datetime.now().astimezone().isoformat(),'',
        '固定原Chart200与HTML200；保留全部400个原ID、原图和原prompt，使用原TreeBLEU与CLIP ViT-B/32。',
        'Chart生成上限2048、HTML8192，temperature=0，模型上下文12288；最终两轮checkpoint，不以test选checkpoint。',
        '本轮数据池/训练规模与旧实验不同，表内结果不能单独归因为筛选方法。', '',
        '## 原表相同汇总口径','',
        'TreeBLEU取可计算代码均值；CLIP取成功得到图像分数的均值。每列实际分母一并列出。','']
    columns=['臂','chart TreeBLEU','chart CLIP','chart 渲染','html TreeBLEU','html CLIP','html 渲染']
    for name,title in [('historical_available_scores',None),('fixed_denominator_zero_failures','固定200分母，渲染失败/指标缺失记0')]:
        if title:md+=['','## '+title,'']
        md+=['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]
        for entry in tables[name]:
            cells=[entry['label']]
            for bench in BENCHES:
                item=entry[bench]
                if item is None:cells+=['待评测','待评测','—'];continue
                for metric in ['treebleu','clip']:
                    v=item[metric]
                    n=item[metric+'_n'] if name=='historical_available_scores' else 200
                    cells.append(f'{v:.4f} (n={n})' if v is not None else 'NA')
                cells.append(f"{item['render_ok']}/200")
            md.append('| '+' | '.join(cells)+' |')
    md+=['','## 训练重叠核查','']
    if audited:
        md+=['原评测样本来自Vinci原语料，本轮全池抽样可能选中；保持原评测集不变并明确披露，不将重叠样本当独立泛化证据。',
            '','|评测集|Janus直接训练命中|Vinci直接训练命中|Janus关联组命中|Vinci关联组命中|','|---|---:|---:|---:|---:|']
        for bench,s in audited['summary'].items():
            md.append(f"|{bench}|{s['direct_selected']['janus']}|{s['direct_selected']['vinci']}|{s['selected_group_overlap']['janus']}|{s['selected_group_overlap']['vinci']}|")
        # Same common-unseen IDs for every arm; optional diagnostic, never replaces the original400.
        clean={b:{r['id'] for r in audited['rows'] if r['bench']==b and not any(r['selected_group_matches'][d] for d in RUNS)} for b in BENCHES}
        diagnostic={}
        for tag,_ in arms:
            diagnostic[tag]={}
            for bench,spec in p['benchmarks'].items():
                path=Path(spec['historical'][tag]['snapshot']) if tag in spec['historical'] else ROOT/'metrics'/bench/(tag+'.json')
                if not path.exists():continue
                rr=[r for r in read(path) if r['id'] in clean[bench]]
                diagnostic[tag][bench]={'n':len(rr),'render_ok':sum(r['render']=='ok' for r in rr),
                    **{m:sum((r.get(m) or 0.0) if r['render']=='ok' else 0.0 for r in rr)/len(rr) if rr else None for m in ['treebleu','clip']}}
        atomic_json(ROOT/'common_unseen_diagnostic.json',{'ids':{b:sorted(ids) for b,ids in clean.items()},'scores':diagnostic,
            'scope':'common unseen under frozen observed groups; subset diagnostic, not original benchmark or proven project-disjoint test'})
        md+=['','共同未见关联组子集的逐臂固定分母分数另存 common_unseen_diagnostic.json；该诊断不替换原400条主表。']
    else:md+=['CPU核查任务尚未完成，暂不作“独立未见评测集”的声明。']
    md+=['','## 自动衔接','',
        'Vinci训练成功→CPU合并最终adapter→GPU生成→CPU渲染/TreeBLEU→GPU CLIP→CPU汇总。',
        'Janus同一链路依赖其正式训练任务成功完成，使用最终checkpoint，不评中间checkpoint冒充最终结果。',
        '最多6张空闲4090；磁盘保留20GiB；独立输出目录，不覆盖旧预测、旧指标或旧报告。','']
    (ROOT/'unified_comparison.md').write_text('\n'.join(md))
    atomic_json(ROOT/'unified_comparison.json',{'updated_at':datetime.now().astimezone().isoformat(),
        'protocol_sha256':sha(ROOT/'protocol.json'),'tables':tables,'overlap_audit_completed':audited is not None})
    with (ROOT/'unified_comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['calibre','tag','bench','treebleu','clip','render_ok','n','treebleu_n','clip_n'])
        for calibre,table in tables.items():
            for arm in table:
                for bench in BENCHES:
                    s=arm[bench]
                    if s:writer.writerow([calibre,arm['tag'],bench,*[s[k] for k in ['treebleu','clip','render_ok','n','treebleu_n','clip_n']]])
    print('Comparison updated:', ROOT/'unified_comparison.md',flush=True)


def launch():
    # Specs are submitted atomically to the already-running supervisor.
    protocol()
    jobs=[]
    def add(name,kind,mode,dataset=None,bench=None,deps=()):
        argv=[str(PY),'-u',str(Path(__file__).resolve()),mode]
        if dataset:argv+=['--dataset',dataset]
        if bench:argv+=['--bench',bench]
        spec={'kind':kind,'gpus':1 if kind=='gpu' else 0,'min_free_gib':20,
            'depends_on':list(deps),'argv':argv,'monitor_stall_seconds':21600,
            'env':{'VLLM_USE_FLASHINFER_SAMPLER':'0','LD_LIBRARY_PATH':str(PY.parent.parent/'lib')+':'+os.environ.get('LD_LIBRARY_PATH','')}}
        path=HOME/'res/selection_v2/runs/queue'/(name+'.json')
        if path.exists():assert read(path)==spec
        else:atomic_json(path,spec)
        jobs.append(name)
    add('700_legacy_holdout_train_overlap','cpu','audit')
    for index,dataset in enumerate(['vinci','janus']):
        merge_id=f'70{index+1}_legacy_holdout_merge_{dataset}'
        gen_id=f'71{index}_legacy_holdout_generate_{dataset}'
        add(merge_id,'cpu','merge',dataset,deps=[f'360_train_random10_{dataset}'])
        add(gen_id,'gpu','generate',dataset,deps=[merge_id])
        render_ids=[]
        for j,bench in enumerate(BENCHES):
            rid=f'72{index*2+j}_legacy_holdout_render_{dataset}_{bench}'
            add(rid,'cpu','render',dataset,bench,[gen_id]);render_ids.append(rid)
        clip_id=f'73{index}_legacy_holdout_clip_{dataset}'
        add(clip_id,'gpu','clip',dataset,deps=render_ids)
        add(f'74{index}_legacy_holdout_report_{dataset}','cpu','report',deps=[clip_id,'700_legacy_holdout_train_overlap'])
    atomic_json(ROOT/'queue_submission.json',{'state':'submitted','jobs':jobs,
        'submitted_at':datetime.now().astimezone().isoformat(),'supervisor':'existing500084'})
    print('Submitted',len(jobs),'dependency jobs',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','audit','merge','generate','render','clip','report','launch'])
    ap.add_argument('--dataset',choices=list(RUNS))
    ap.add_argument('--bench',choices=list(BENCHES))
    args=ap.parse_args()
    if args.mode in ['prepare','audit','report','launch']:
        globals()[args.mode]()
    elif args.mode=='render':render(args.dataset,args.bench)
    else:globals()[{'clip':'clip_scores'}.get(args.mode,args.mode)](args.dataset)


if __name__=='__main__':main()
