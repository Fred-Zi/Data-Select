"""Final Vinci Focus adapters on the frozen legacy 400-example evaluation."""
import argparse
import shutil
import sqlite3
from pathlib import Path

import legacy_holdout_eval_20261106 as ref
from legacy_holdout_eval_20261106 import HOME, ROOT, BASE, read, sha, reserve, protocol, atomic_json
from recover_janus_chart_render_20261106 import DecodeSafeSubprocess

def tag(arm):
    return f'vinci_focus_{arm}_mid17_20_seed42_final'

def manifest(arm):
    return HOME/f'data/manifests/training_focus_mid17_20_20261113/vinci_focus_{arm}_mid17_20.json'

def merge(arm):
    protocol()
    m = read(manifest(arm))
    assert m['arm'] == arm and m['records'] == 132884 and m['layers'] == [17,18,19,20]
    train = Path(m['output_dir'])
    assert read(train/'execution_status.json')['state'] == 'completed'
    latest = read(train/'latest_checkpoint.json')
    checkpoint = Path(latest['directory'])
    state = read(checkpoint/'trainer_state.json')
    assert checkpoint == train/'checkpoint-16612' and latest['step'] == state['global_step'] == 16612 and state['epoch'] >= 2
    assert all((checkpoint/f).exists() for f in ['adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth'])
    provenance = dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint/'adapter_model.safetensors'),
        adapter_config_sha256=sha(checkpoint/'adapter_config.json'),global_step=16612,training_manifest=str(manifest(arm)),
        manifest_sha256=sha(manifest(arm)),protocol_sha256=sha(ROOT/'protocol.json'))
    dest = ROOT/'models'/tag(arm)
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
    print('Merged final checkpoint:', arm, checkpoint, flush=True)

def report():
    import numpy as np
    protocol()
    arms = ('bottom','top','random')
    files={a:manifest(a) if a!='random' else HOME/'data/manifests/training_10pct_20261101/vinci_random10.json' for a in arms}
    chosen={a:set(map(int,np.load(read(f)['ids']))) for a,f in files.items()}
    targets=read(ROOT/'training_overlap_audit.json')['rows']
    seen={r['group_id']:set() for r in targets}
    with sqlite3.connect('file:'+read(files['bottom'])['split']+'?mode=ro',uri=True) as db:
        for sid,g in db.execute('SELECT id,group_id FROM samples'):
            if g in seen: seen[g].update(a for a in arms if sid in chosen[a])
    summary=[]
    for b in ref.BENCHES:
        expected={r['id'] for r in ref.samples(b)}
        clean={r['id'] for r in targets if r['bench']==b and not seen[r['group_id']]}
        for a in arms:
            t=tag(a) if a!='random' else 'vinci_random10_seed42_final'
            rows=read(ROOT/'metrics'/b/(t+'.json'))
            assert len(rows)==200 and {r['id'] for r in rows}==expected
            for mode in ('available','fixed200','common_unseen'):
                rr=rows if mode!='common_unseen' else [r for r in rows if r['id'] in clean]
                row=dict(bench=b,arm=a,mode=mode,n=len(rr),rendered=sum(r['render']=='ok' for r in rr))
                for k in ('treebleu','clip'):
                    vals=[r[k] for r in rr if r[k] is not None] if mode=='available' else [(r[k] or 0) if r['render']=='ok' else 0 for r in rr]
                    row[k]=sum(vals)/len(vals) if vals else None
                    row[k+'_n']=len(vals)
                summary.append(row)
    atomic_json(ROOT/'midfocus_final_comparison.json',summary)
    md=['# Vinci L17–20 Focus vs Random 10%','',
        'available：按各指标可计算数取均值；fixed200：全体200例，渲染失败或缺失记零；common_unseen：排除三组训练命中的关联组后，失败记零。','',
        '|域|模型|口径|渲染成功/样本数|TreeBLEU (n)|CLIP (n)|','|---|---|---|---:|---:|---:|']
    for r in summary:
        fmt=lambda k: f"{r[k]:.4f} ({r[k+'_n']})" if r[k] is not None else 'NA'
        md.append(f"|{r['bench']}|{r['arm']}|{r['mode']}|{r['rendered']}/{r['n']}|{fmt('treebleu')}|{fmt('clip')}|")
    (ROOT/'midfocus_final_comparison.md').write_text('\n'.join(md)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['merge','generate','chart','html','clip','report'])
    p.add_argument('arm',nargs='?',choices=['bottom','top'])
    a=p.parse_args()
    if a.mode=='report':report()
    else:
        assert a.arm
        ref.RUNS['vinci']=tag(a.arm)
        if a.mode=='merge':merge(a.arm)
        elif a.mode=='generate':ref.generate('vinci')
        elif a.mode=='clip':ref.clip_scores('vinci')
        else:
            if a.mode=='chart':ref.subprocess=DecodeSafeSubprocess()
            ref.render('vinci',a.mode)
