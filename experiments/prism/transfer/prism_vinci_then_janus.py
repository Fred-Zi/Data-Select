"""PRISM selected-only LoRA training with sample-boundary recovery and dev stopping."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import hashlib
import json
import math
import os
import pathlib
import sqlite3
import sys
import time

import numpy as np
import torch

import prism_data as data
from prism_sft_data import TRAIN, Records, cache_for, catalog, ready_path
from prism_sft_batch import backward
import janus_visual as visual
from safetensors.torch import load_file

PARENT_SHA256 = 'a2d5fe9b643b10ae371afaa420b519dcb203e2f5461ccb07ef047851b149c413'
PARENT_ROOT = data.ROOT / 'artifacts/fullscale/prism/sft-top10/VinciCoder'
OUTPUT = data.ROOT / 'artifacts/fullscale/prism/sft-vinci-then-janus-visual-top10/JanusCode'
PRISM_VARIANT = 'PRISM-v5-VinciTop10-then-JanusVisualTop10'


sys.path.insert(0,str(data.ROOT/'v2'))
from runtime import base_model, chunk_loss, encode, lora_model, native, processor

PRE_BATCH_TRAINER_SHA256 = '078ba585f0b15bd261849df9b44c918d08f500f757b4887b422ba0992cb05df4'


def checkpoint(path,obj,max_bytes):
    data.guard(data.ROOT,max_bytes+64*2**20)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def rng():
    return {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()}


def set_rng(r):
    torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',choices=data.SOURCES);ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--stop-after-micro',type=int);args=ap.parse_args()
    assert args.source == visual.SOURCE and not args.pilot and not args.stop_after_micro
    data.CFG.update(persistent_reserve_bytes=3*2**30, scratch_reserve_bytes=3*2**30)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==1
    torch.manual_seed(42);torch.set_num_threads(4);data.verify_frozen()
    train,dev,selection=visual.catalog(args.source);cache=visual.CACHE
    ready=json.loads((cache/'ready-top10.json').read_text())
    assert ready['selection_sha256']==selection and ready['pilot']==args.pilot
    assert ready['source']==args.source and ready['train']==len(train) and ready['dev']==len(dev)
    assert ready['index_sha256']==data.REPORT['sample_index_sha256']
    root=OUTPUT
    parent=json.loads((PARENT_ROOT/'complete.json').read_text())
    assert parent['convergence_criterion_met'] and parent['best']['best_step']==1712
    parent_dir=data.ROOT/parent['adapter']
    assert parent_dir == PARENT_ROOT/'best-1712'
    weights=parent_dir/'adapter_model.safetensors'
    assert data.sha_file(weights)==parent['adapter_sha256']==PARENT_SHA256
    parent_config=json.loads((parent_dir/'adapter_config.json').read_text())
    assert (parent_config['r'],parent_config['lora_alpha'],parent_config['lora_dropout'])==(16,32,.05)
    lineage=dict(adapter=parent['adapter'],sha256=PARENT_SHA256,step=1712,
                 selected_sha256=parent['selection_sha256'],optimizer='fresh AdamW',scheduler='fresh Janus schedule')
    root.mkdir(parents=True,exist_ok=True)
    lease=(root/'run.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.pilot and (root/'complete.json').exists():return
    files=['fullscale/prism_vinci_then_janus.py','fullscale/janus_visual.py','fullscale/prism_sft_data.py','fullscale/prism_data.py','v2/runtime.py','scripts/common.py',
           'configs/fullscale/run.json','configs/run.json','configs/fullscale/prism.json','environment.lock','source_lock.json']
    if not args.pilot:
        files.extend(['fullscale/selection_contract.py','configs/fullscale/selection.json','fullscale/prism_sft_batch.py'])
    opts={'source':args.source,'pilot_unranked':args.pilot,'selection_sha256':selection,
          'variant':data.CFG['variant'] if args.pilot else PRISM_VARIANT,'frozen_index_sha256':data.REPORT['sample_index_sha256'],
          'train_ids_sha256':hashlib.sha256(train.tobytes()).hexdigest(),'dev_ids_sha256':hashlib.sha256(dev.tobytes()).hexdigest(),
          'files':{p:data.sha_file(data.ROOT/p) for p in files},'training':dict(TRAIN,reset_base_before_each_final_SFT=False,stage_status='Vinci adapter continued on visual Janus'),'base_reset':False,'initialization':lineage}
    identity=root/'identity.json'
    if identity.exists():
        previous=json.loads(identity.read_text())
        assert previous==opts,'unsafe stage-two resume: identity changed'
    else:data.dump(identity,opts)
    if (root/'complete.json').exists():return

    # Each epoch's tail is filled by the start of that epoch's deterministic shuffle.
    # This visits every selected example and keeps every update at effective batch 16.
    eb=TRAIN['effective_batch'];steps_epoch=math.ceil(len(train)/eb)
    total=steps_epoch*(1 if args.pilot else TRAIN['max_epochs'])
    warm=max(1,math.ceil(total*TRAIN['warmup_fraction']))
    eval_every=max(1,math.ceil(steps_epoch*TRAIN['dev_evaluate_every_epoch_fraction']))
    epoch_no=-1;order=None

    def batch_ids(step):
        nonlocal epoch_no,order
        epoch,j=divmod(step,steps_epoch)
        if epoch!=epoch_no:
            order=np.random.default_rng(np.random.SeedSequence([42,epoch])).permutation(train);epoch_no=epoch
        return order[(np.arange(eb)+j*eb)%len(order)]

    proc=processor();records=Records(cache);model=lora_model()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(params)==504 and sum(p.numel() for p in params.values())==43646976
    param_bytes=sum(p.numel()*p.element_size() for p in params.values())
    # The target module list comes from the original language-only trainer.
    # Verify exact tensor identity before handing parameters to the optimizer.
    saved_parent=load_file(str(weights),device='cpu')
    assert {name.replace('.default.', '.') for name in params} == set(saved_parent)
    with torch.no_grad():
        for name, param in params.items():
            source=saved_parent[name.replace('.default.', '.')]
            assert param.shape==source.shape and param.dtype==source.dtype
            param.copy_(source)
            assert torch.equal(param.cpu(),source)
    del saved_parent,source
    witness=next(p for n,p in params.items() if 'lora_B' in n)
    parent_witness=witness.detach().clone()
    assert parent_witness.count_nonzero()
    data.dump(root/'parent_verified.json',dict(lineage,matched_tensors=len(params),trainable_numel=sum(p.numel() for p in params.values())))
    print('PARENT_ADAPTER_VERIFIED',PARENT_SHA256,len(params),flush=True)
    optimizer=torch.optim.AdamW(params.values(),lr=TRAIN['lr'],betas=tuple(TRAIN['betas']),eps=TRAIN['eps'],weight_decay=TRAIN['weight_decay'])
    journal=sqlite3.connect(root/'samples.sqlite');journal.execute('PRAGMA synchronous=FULL')
    journal.execute('CREATE TABLE IF NOT EXISTS micro (step INTEGER, idx INTEGER, payload TEXT, PRIMARY KEY(step,idx))')
    journal.execute('CREATE TABLE IF NOT EXISTS dev (step INTEGER, key TEXT, loss REAL, tokens INTEGER, PRIMARY KEY(step,key))')
    journal.execute('CREATE TABLE IF NOT EXISTS updates (step INTEGER PRIMARY KEY, payload TEXT)');journal.commit()
    state_path=root/'optimizer.pt';micro_path=root/'last_sample.pt'
    writer=ThreadPoolExecutor(max_workers=1) if not args.pilot else None
    pending=None

    def progress(**kwargs):
        data.dump(root/'progress.json',{'source':args.source,'pilot_unranked':args.pilot,'selected_N':len(train),'dev_N':len(dev),
                  'planned_max_updates':total,'steps_per_epoch':steps_epoch,'gpu':os.environ['CUDA_VISIBLE_DEVICES'],**kwargs})

    def save_state(step,early):
        checkpoint(state_path,{'step':step,'trainable':{n:p.detach().cpu() for n,p in params.items()},'optimizer':optimizer.state_dict(),
                              'rng':rng(),'early':early},3*param_bytes+16*2**20)

    def encode_record(i):
        b,meta=encode(proc,records.get(i),TRAIN['max_length']);x=data.INDEX[i]
        assert meta['tokens']==int(x['tokens']) and meta['supervised_tokens']==int(x['supervised'])
        return b,meta

    def write_entries(step,start,entries):
        journal.executemany('INSERT OR REPLACE INTO micro VALUES (?,?,?)',
                            [(step,start+j,json.dumps(entry)) for j,entry in enumerate(entries)])
        journal.commit()

    def drain_checkpoint():
        nonlocal pending
        if pending is not None:
            future, step, idx, entries = pending
            future.result()
            write_entries(step,idx,entries)
            pending=None

    def restore_micro(saved,ids):
        begin=saved['next_micro']
        start=saved.get('start_micro',begin-1)
        entries=saved['entries'] if 'entries' in saved else [saved['entry']]
        assert 0<=start<begin<=eb and [e['record_key'] for e in entries]==[data.key(i) for i in ids[start:begin]]
        set_rng(saved['rng'])
        for n,g in saved['grads'].items():
            params[n].grad=g.cuda() if g is not None else None
        write_entries(saved['step'],start,entries)
        return begin,entries[-1]

    def evaluate(step):
        model.eval();by_key={k:(loss,n) for k,loss,n in journal.execute('SELECT key,loss,tokens FROM dev WHERE step=?',(step,))}
        for i in dev:
            k=data.key(i)
            if k in by_key:continue
            b,meta=encode_record(i);b={k:v.cuda() for k,v in b.items()}
            with torch.inference_mode():loss=float(chunk_loss(model,b))
            assert math.isfinite(loss);n=meta['supervised_tokens'];del b
            data.guard(data.ROOT,2**20)
            journal.execute('INSERT INTO dev VALUES (?,?,?,?)',(step,k,loss,n));journal.commit();by_key[k]=(loss,n)
        model.train()
        return sum(loss*n for loss,n in by_key.values())/sum(n for _,n in by_key.values())

    early={'best_loss':None,'best_step':None,'plateau_reference':None,'patience':0,'evaluated_step':None,'stop':False}
    step=0;resume=None
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=True)
        assert set(state['trainable'])==set(params)
        model.load_state_dict(state['trainable'],strict=False);optimizer.load_state_dict(state['optimizer']);set_rng(state['rng'])
        step,early=state['step'],state['early'];del state
        if micro_path.exists():
            saved=torch.load(micro_path,map_location='cpu',weights_only=True)
            if saved['step']==step:resume=saved
            del saved
    else:save_state(step,early)
    torch.cuda.reset_peak_memory_stats();model.train();started=time.monotonic();seen_micro=0
    while True:
        if (step==0 or step%eval_every==0 or step==total) and early['evaluated_step']!=step:
            ce=evaluate(step);best=early['best_loss'];r=early['plateau_reference'];min_delta=TRAIN['minimum_relative_dev_CE_improvement']
            early['evaluated_step']=step
            if r is None or ce < r*(1-min_delta):early.update(plateau_reference=ce,patience=0)
            else:early['patience']+=1
            if step>0 and (best is None or ce<best):
                data.guard(data.ROOT,2*param_bytes+16*2**20)
                adapter=root/f'best-{step}';model.save_pretrained(adapter,safe_serialization=True)
                for p in adapter.iterdir():
                    if p.is_file():
                        with p.open('rb') as f:os.fsync(f.fileno())
                replaced=early['best_step'];early.update(best_loss=ce,best_step=step)
            else:replaced=None
            early['stop']=(not args.pilot and step>=steps_epoch*TRAIN['minimum_epochs_before_early_stop']
                           and early['patience']>=TRAIN['patience_evaluations'])
            save_state(step,early)
            if replaced is not None:
                previous=root/f'best-{replaced}'
                if previous.is_dir():
                    import shutil
                    shutil.rmtree(previous)
            print('DEV',step,ce,json.dumps(early),flush=True)
            progress(committed_updates=step,latest_dev_CE=ce,early=early,training_started=step>0)
        if step>=total or early['stop']:break
        ids=batch_ids(step);den=int(data.INDEX['supervised'][ids].sum());assert den>0
        optimizer.zero_grad(set_to_none=True);begin=0
        if resume is not None:
            begin,last_entry=restore_micro(resume,ids)
            data.dump(root/'resume_evidence.json',{'step':step,'micro':begin,'restored_gradients':sum(g is not None for g in resume['grads'].values()),
                       'last_key':last_entry['record_key']});resume=None
        for j in range(begin,eb):
            i=ids[j]
            batch,meta=encode_record(i)
            before=rng()
            force_recompute=args.pilot
            while True:
                try:
                    means,offload=backward(model,[batch],[meta],den,proc.tokenizer.pad_token_id,chunk_loss,
                                           force_recompute=force_recompute)
                except torch.OutOfMemoryError:
                    if force_recompute:
                        raise
                else:
                    break
                drain_checkpoint()
                optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                if j:
                    saved=torch.load(micro_path,map_location='cpu',weights_only=True)
                    assert saved['step']==step and saved['next_micro']==j
                    restore_micro(saved,ids);del saved
                set_rng(before)
                force_recompute=True
                print('ACTIVATION_RECOMPUTE_RETRY',step,j,meta['tokens'],flush=True)
            entry={'record_key':data.key(i),'loss':means[0],'tokens':meta['tokens'],
                   'supervised':meta['supervised_tokens'],'activation_cpu_offload':offload}
            assert math.isfinite(entry['loss'])
            drain_checkpoint()
            payload={'step':step,'next_micro':j+1,'entry':entry,'rng':rng(),
                     'grads':{n:p.grad.detach().cpu() if p.grad is not None else None for n,p in params.items()}}
            if writer is None:
                checkpoint(micro_path,payload,param_bytes+8*2**20)
                write_entries(step,j,[entry])
            else:
                future=writer.submit(checkpoint,micro_path,payload,param_bytes+8*2**20)
                pending=(future,step,j,[entry])
            del payload
            seen_micro+=1
            if args.stop_after_micro and seen_micro==args.stop_after_micro:raise SystemExit(75)
            if offload:torch.cuda.empty_cache()
        drain_checkpoint()
        gn=float(torch.nn.utils.clip_grad_norm_(params.values(),TRAIN['gradient_clip'],error_if_nonfinite=True))
        fraction=(step+1)/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
        lr=TRAIN['lr']*fraction
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.step();step+=1
        entries=[json.loads(p) for p, in journal.execute('SELECT payload FROM micro WHERE step=? ORDER BY idx',(step-1,))]
        assert len(entries)==eb
        update={'step':step,'gradient_norm':gn,'adapter_B_delta':float((witness.detach()-parent_witness).norm()),'lr':lr,'effective_batch':eb,
                'microbatch':1,'overlapped_sample_checkpoints':writer is not None,
                'loss':sum(x['loss']*x['supervised'] for x in entries)/den,'peak_allocated':torch.cuda.max_memory_allocated(),
                'seconds_this_invocation':time.monotonic()-started}
        assert update['adapter_B_delta']>0
        journal.execute('INSERT OR REPLACE INTO updates VALUES (?,?)',(step,json.dumps(update)));journal.commit()
        save_state(step,early)
        progress(committed_updates=step,training_started=True,last_update=update);print('OPTIMIZER',json.dumps(update),flush=True)

    # Reload a new base with the chosen adapter and run isolated inference on dev.
    best=root/f"best-{early['best_step']}";assert best.is_dir()
    del optimizer,model,params,witness;gc.collect();torch.cuda.empty_cache()
    from peft import PeftModel
    model=PeftModel.from_pretrained(base_model(),best).eval()
    r=records.get(dev[0]);msgs,images=native(r)
    text=proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
    b={k:v.cuda() for k,v in proc(text=[text],images=images or None,return_tensors='pt').items()}
    with torch.inference_mode():out=model.generate(**b,max_new_tokens=8,do_sample=False,use_cache=True)
    new=out[0,b['input_ids'].shape[1]:].tolist();assert new
    data.dump(root/'complete.json',{'updates':step,'initialization':lineage,'selection_sha256':selection,'train_N':len(train),'dev_N':len(dev),'best':early,
              'stop_reason':'dev_plateau' if early['stop'] else 'budget_exhausted','convergence_criterion_met':early['stop'],
              'pilot_unranked':args.pilot,'adapter':str(best.relative_to(data.ROOT)),'adapter_sha256':data.sha_file(best/'adapter_model.safetensors'),
              'reload_inference':{'record_key':data.key(dev[0]),'new_token_ids':new,'generated_code_executed':False}})
    micro_path.unlink(missing_ok=True)
    if not args.pilot:state_path.unlink(missing_ok=True)
    journal.close();print('SFT_COMPLETE',step,early['stop'],flush=True)


if __name__=='__main__':main()
