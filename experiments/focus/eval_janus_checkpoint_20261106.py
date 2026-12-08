"""Evaluate the latest saved Janus checkpoint without changing the final-run protocol."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

import legacy_holdout_eval_20261106 as reference
from runtime import atomic_json

WORKSPACE = Path('/storage/zjs')
ROOT = reference.ROOT
STEP = 8500
TAG = f'janus_random10_seed42_ck{STEP}'
SNAPSHOT = ROOT/'adapter_snapshots'/TAG
MANIFEST = ROOT/f'{TAG}_run.json'
PYTHON = reference.PY


def validate():
    reference.protocol()
    info = reference.read(MANIFEST)
    assert info['step'] == STEP and info['tag'] == TAG and not info['final_checkpoint']
    assert reference.sha(__file__) == info['wrapper_sha256']
    for name,digest in info['snapshot_sha256'].items():
        assert reference.sha(SNAPSHOT/name) == digest
    return info


def prepare():
    reference.protocol()
    if MANIFEST.exists():
        validate()
        return
    reference.reserve(1)
    training = WORKSPACE/'res/selection_v2/training/janus_random10_seed42_20261101'
    latest = reference.read(training/'latest_checkpoint.json')
    assert latest['step'] == STEP, 'Latest saved checkpoint changed: explicitly pin the requested snapshot'
    source = Path(latest['directory'])
    trainer = reference.read(source/'trainer_state.json')
    assert trainer['global_step'] == STEP
    assert trainer['epoch'] < 2.0
    SNAPSHOT.mkdir(parents=True,exist_ok=True)
    files = ['adapter_model.safetensors','adapter_config.json','trainer_state.json']
    if (source/'additional_config.json').exists():
        files.append('additional_config.json')
    hashes = {}
    for name in files:
        before = reference.sha(source/name)
        dest = SNAPSHOT/name
        temporary = dest.with_suffix(dest.suffix+'.copying')
        shutil.copyfile(source/name,temporary)
        assert reference.sha(temporary) == before == reference.sha(source/name)
        temporary.replace(dest)
        hashes[name] = before
    atomic_json(MANIFEST,{'state':'snapshot_frozen','tag':TAG,'step':STEP,
        'epoch':trainer['epoch'],'source_checkpoint':str(source),'snapshot':str(SNAPSHOT),
        'final_checkpoint':False,'selection_rule':'latest fully saved checkpoint at user request, not selected by test performance',
        'frozen_at':datetime.now().astimezone().isoformat(),
        'snapshot_sha256':hashes,'reference_protocol_sha256':reference.sha(ROOT/'protocol.json'),
        'wrapper_sha256':reference.sha(__file__),
        'scope':'Additional intermediate-checkpoint evaluation; original final-checkpoint jobs unchanged'})
    report()
    print('Frozen snapshot',TAG,'epoch',trainer['epoch'],flush=True)


def merge():
    info = validate()
    reference.reserve(19)
    dest = ROOT/'models'/TAG
    provenance = {'adapter':str(SNAPSHOT),
        'adapter_sha256':info['snapshot_sha256']['adapter_model.safetensors'],
        'adapter_config_sha256':info['snapshot_sha256']['adapter_config.json'],
        'global_step':STEP,'final_checkpoint':False,
        'source_checkpoint':info['source_checkpoint']}
    marker = dest/'merge_complete.json'
    if marker.exists():
        assert reference.read(marker)['provenance'] == provenance
        return
    import torch
    from transformers import Qwen3VLForConditionalGeneration,Qwen3VLProcessor
    from peft import PeftModel
    model = Qwen3VLForConditionalGeneration.from_pretrained(reference.BASE,dtype=torch.bfloat16,device_map='cpu')
    model = PeftModel.from_pretrained(model,SNAPSHOT).merge_and_unload(safe_merge=True)
    dest.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(dest,safe_serialization=True,max_shard_size='2GB')
    Qwen3VLProcessor.from_pretrained(reference.BASE).save_pretrained(dest)
    for filename in ['vocab.json','merges.txt','tokenizer.json','generation_config.json']:
        if (reference.BASE/filename).exists() and not (dest/filename).exists():
            shutil.copyfile(reference.BASE/filename,dest/filename)
    index = reference.read(dest/'model.safetensors.index.json')
    assert all((dest/f).exists() for f in set(index['weight_map'].values()))
    reference.reserve()
    atomic_json(marker,{'state':'completed','provenance':provenance,
        'processor_config_sha256':reference.sha(dest/'processor_config.json'),
        'weight_files':{f:(dest/f).stat().st_size for f in sorted(set(index['weight_map'].values()))}})
    print('Merged intermediate checkpoint',STEP,flush=True)


def use_checkpoint():
    validate()
    # Only this child process changes the output tag. Frozen final evaluation source is untouched.
    reference.RUNS = dict(reference.RUNS,janus=TAG)


def report():
    info = validate()
    p = reference.protocol()
    arms = reference.HISTORY+[
        ('vinci_random10_seed42_final','Vinci Random10% final'),
        (TAG,f'Janus Random10% checkpoint-{STEP}（中间权重）')]
    audit = reference.read(ROOT/'training_overlap_audit.json')
    unseen = {b:{r['id'] for r in audit['rows'] if r['bench']==b and
        not any(r['selected_group_matches'][d] for d in ['janus','vinci'])} for b in reference.BENCHES}
    rows = {}
    for tag,_ in arms:
        rows[tag] = {}
        for bench,spec in p['benchmarks'].items():
            if tag in spec['historical']:
                h=spec['historical'][tag]
                assert reference.sha(h['snapshot']) == h['sha256']
                path=Path(h['snapshot'])
            else:
                path=ROOT/'metrics'/bench/(tag+'.json')
            if not path.exists():
                continue
            rr=reference.read(path)
            assert len(rr)==200 and {r['id'] for r in rr}=={r['id'] for r in reference.samples(bench)}
            rows[tag][bench]=rr
    tables={}
    for mode in ['historical_available_scores','fixed_denominator_zero_failures','common_unseen_zero_failures']:
        table=[]
        for tag,label in arms:
            entry={'tag':tag,'label':label}
            for bench in reference.BENCHES:
                if bench not in rows[tag]:
                    entry[bench]=None
                    continue
                rr=rows[tag][bench]
                if mode=='common_unseen_zero_failures':
                    rr=[r for r in rr if r['id'] in unseen[bench]]
                score={'n':len(rr),'render_ok':sum(r['render']=='ok' for r in rr),
                    'truncated':sum(bool(r.get('generation',{}).get('truncated')) for r in rr)
                        if tag in [TAG,'vinci_random10_seed42_final'] else None}
                for metric in ['treebleu','clip']:
                    values=[r[metric] for r in rr if r.get(metric) is not None]
                    score[metric+'_n']=len(values)
                    score[metric]=(sum(values)/len(values) if values else None) if mode=='historical_available_scores' else (
                        sum((r.get(metric) or 0.0) if r['render']=='ok' else 0.0 for r in rr)/len(rr) if rr else None)
                entry[bench]=score
            table.append(entry)
        tables[mode]=table
    md=[f'# Janus checkpoint-{STEP} 临时评测与统一对比','',
        '更新时间：'+datetime.now().astimezone().isoformat(),'',
        f"固定权重：{info['source_checkpoint']}，epoch={info['epoch']:.6f}。",
        '**这是用户指定的最新已保存中间checkpoint，不是两轮最终模型，也未按测试成绩挑选checkpoint。**',
        '沿用原Chart200 + HTML200、原图/原prompt、TreeBLEU与CLIP ViT-B/32；greedy，上限2048/8192，context12288。',
        '原训练和最终checkpoint评测任务继续运行；本报告使用独立tag与权重快照，不覆盖最终结果。','']
    for mode,title in [('historical_available_scores','原表口径：可计算分数均值'),
        ('fixed_denominator_zero_failures','固定200分母：渲染失败/缺失指标记0'),
        ('common_unseen_zero_failures','共同未见关联组子集：固定子集分母，失败记0')]:
        md+=['## '+title,'','|模型|Chart TreeBLEU|Chart CLIP|Chart渲染|HTML TreeBLEU|HTML CLIP|HTML渲染|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for entry in tables[mode]:
            cells=[entry['label']]
            for bench in reference.BENCHES:
                s=entry[bench]
                if s is None:
                    cells+=['待评测','待评测','—'];continue
                for metric in ['treebleu','clip']:
                    n=s[metric+'_n'] if mode=='historical_available_scores' else s['n']
                    cells.append(f"{s[metric]:.4f} (n={n})" if s[metric] is not None else 'NA')
                cells.append(f"{s['render_ok']}/{s['n']}")
            md.append('| '+' | '.join(cells)+' |')
        md.append('')
    md+=['## 限制与运行状态','',
        '旧评测原样保留：Vinci直接训练命中Chart8/HTML16条，关联组命中14/20；Janus关联组命中6/3。',
        '共同未见子集为Chart183/HTML179，仅保证已观测关联组未见，不证明项目完全独立。',
        '训练来源/样本数与旧实验不同，不能把表中差异单独归因为筛选方法。','',
        '|模型|Chart触顶生成|HTML触顶生成|','|---|---:|---:|']
    for tag,label in arms[-2:]:
        ss=[rows[tag].get(b) for b in reference.BENCHES]
        counts=[str(sum(bool(r.get('generation',{}).get('truncated')) for r in rr)) if rr is not None else '待评测' for rr in ss]
        md.append('|'+label+'|'+'|'.join(counts)+'|')
    filename=ROOT/f'janus_ck{STEP}_comparison'
    filename.with_suffix('.md').write_text('\n'.join(md)+'\n')
    atomic_json(filename.with_suffix('.json'),{'updated_at':datetime.now().astimezone().isoformat(),
        'checkpoint':info,'reference_protocol_sha256':reference.sha(ROOT/'protocol.json'),'tables':tables})
    with filename.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['calibre','tag','bench','treebleu','clip','render_ok','n'])
        for mode,table in tables.items():
            for entry in table:
                for bench in reference.BENCHES:
                    s=entry[bench]
                    if s:writer.writerow([mode,entry['tag'],bench,s['treebleu'],s['clip'],s['render_ok'],s['n']])
    print('Checkpoint comparison updated',filename.with_suffix('.md'),flush=True)


def launch():
    validate()
    definitions=[
        ('703_janus_ck8500_merge','cpu','merge',None,[]),
        ('704_janus_ck8500_generate','gpu','generate',None,['703_janus_ck8500_merge']),
        ('705_janus_ck8500_render_chart','cpu','render','chart',['704_janus_ck8500_generate']),
        ('706_janus_ck8500_render_html','cpu','render','html',['704_janus_ck8500_generate']),
        ('707_janus_ck8500_clip','gpu','clip',None,['705_janus_ck8500_render_chart','706_janus_ck8500_render_html']),
        ('708_janus_ck8500_report','cpu','report',None,['707_janus_ck8500_clip'])]
    for name,kind,mode,bench,deps in definitions:
        argv=[str(PYTHON),'-u',str(Path(__file__).resolve()),mode]
        if bench:argv+=['--bench',bench]
        spec={'kind':kind,'gpus':int(kind=='gpu'),'min_free_gib':20,'depends_on':deps,
            'argv':argv,'monitor_stall_seconds':21600,'env':{
                'PLAYWRIGHT_BROWSERS_PATH':'/home/xzy/.cache/ms-playwright',
                'VLLM_USE_FLASHINFER_SAMPLER':'0',
                'LD_LIBRARY_PATH':str(PYTHON.parent.parent/'lib')+':'+os.environ.get('LD_LIBRARY_PATH','')}}
        dest=WORKSPACE/'res/selection_v2/runs/queue'/(name+'.json')
        if dest.exists():assert reference.read(dest)==spec
        else:atomic_json(dest,spec)
    atomic_json(ROOT/f'{TAG}_queue.json',{'state':'submitted','jobs':[d[0] for d in definitions],
        'priority':'lexically before finalJanus generation; never share occupied GPUs',
        'submitted_at':datetime.now().astimezone().isoformat()})
    print('Submitted six intermediate-checkpoint evaluation jobs',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','merge','generate','render','clip','report','launch'])
    parser.add_argument('--bench',choices=list(reference.BENCHES))
    args=parser.parse_args()
    if args.mode in ['prepare','merge','report','launch']:
        globals()[args.mode]()
    else:
        use_checkpoint()
        if args.mode=='generate':reference.generate('janus')
        elif args.mode=='render':reference.render('janus',args.bench)
        elif args.mode=='clip':reference.clip_scores('janus')


if __name__=='__main__':main()
