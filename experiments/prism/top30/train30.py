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

PROJECT = pathlib.Path(__file__).resolve().parent
REFERENCE = pathlib.Path(os.environ['PRISM_REFERENCE'])
sys.path.insert(0, str(REFERENCE/'fullscale'))
import prism_data as data
from prism_sft_data import TRAIN
from packed_records import Records
from batch40 import backward

from safetensors.torch import load_file

PRISM_VARIANT = 'PRISM-v5-Vinci30-then-JanusVisual30-epoch1'
sys.path.insert(0,str(data.ROOT/'v2'))
from runtime import base_model, chunk_loss, encode, lora_model, native, processor

PRE_BATCH_TRAINER_SHA256 = '078ba585f0b15bd261849df9b44c918d08f500f757b4887b422ba0992cb05df4'


def checkpoint(path,obj,max_bytes):
    data.guard(data.ROOT,max_bytes+64*2**20)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def to_cpu_together(values):
    """One GPU-to-host synchronization per tensor family. Views share immutable host storage."""
    if not values:
        return []
    assert all(v.is_cuda and v.dtype==values[0].dtype for v in values)
    host=torch.cat([v.detach().reshape(-1) for v in values]).cpu()
    return [part.view(v.shape) for part,v in zip(host.split([v.numel() for v in values]),values)]


def rng():
    return {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()}


def set_rng(r):
    torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state(r['cuda'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',choices=data.SOURCES);ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--stop-after-micro',type=int);args=ap.parse_args()
    assert not args.pilot and not args.stop_after_micro
    data.CFG.update(persistent_reserve_bytes=3*2**30, scratch_reserve_bytes=3*2**30)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==1
    # Publish the training CUDA context immediately, before slow storage reads.
    import subprocess
    def verify_device():
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        for line in rows.splitlines():
            gpu,pid=(item.strip() for item in line.split(','))
            if gpu==os.environ['CUDA_VISIBLE_DEVICES'] and pid!=str(os.getpid()):
                raise SystemExit(75)
    verify_device()
    torch.empty(1,device='cuda')
    verify_device()
    torch.manual_seed(42);torch.set_num_threads(4);data.verify_frozen()
    frozen=PROJECT/'selection'
    info=json.loads((frozen/'lock.json').read_text())[args.source]
    def cohort(split):
        p=frozen/f'{args.source}.{split}.npy'
        assert data.sha_file(p)==info[split+'_sha256']
        return np.load(p)
    train,dev=cohort('train'),cohort('dev')
    selection=info['ids_sha256']
    assert len(train)==info['k'] and len(dev)==info['dev'] and info['index_sha256']==data.REPORT['sample_index_sha256']
    assert hashlib.sha256(''.join(data.key(i)+'\n' for i in train).encode()).hexdigest()==selection
    root=PROJECT/'output'/args.source
    weights=None
    lineage={'initialization':'fresh Qwen3-VL-8B-Instruct base', 'optimizer':'fresh AdamW','base_revision':'0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'}
    if args.source=='JanusCode':
        parent=json.loads((PROJECT/'output/VinciCoder/complete.json').read_text())
        assert parent['unique_train_seen']==410469 and parent['updates']==25655 and parent['epoch']==1
        weights=PROJECT/parent['adapter']/'adapter_model.safetensors'
        assert data.sha_file(weights)==parent['adapter_sha256']
        lineage.update(initialization='VinciCoder 30% epoch end',step=parent['updates'],sha256=parent['adapter_sha256'])
    root.mkdir(parents=True,exist_ok=True)
    lease=(root/'run.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.pilot and (root/'complete.json').exists():return
    files=['fullscale/prism_sft_data.py','fullscale/prism_data.py','v2/runtime.py','scripts/common.py',
           'configs/fullscale/run.json','configs/run.json','configs/fullscale/prism.json','environment.lock','source_lock.json']
    if not args.pilot:
        files.extend(['fullscale/selection_contract.py','configs/fullscale/selection.json','fullscale/prism_sft_batch.py'])
    opts={'source':args.source,'pilot_unranked':args.pilot,'selection_sha256':selection,
          'variant':data.CFG['variant'] if args.pilot else PRISM_VARIANT,'frozen_index_sha256':data.REPORT['sample_index_sha256'],
          'train_ids_sha256':hashlib.sha256(train.tobytes()).hexdigest(),'dev_ids_sha256':hashlib.sha256(dev.tobytes()).hexdigest(),
          'files':{**{p:data.sha_file(data.ROOT/p) for p in files},**{p:data.sha_file(PROJECT/p) for p in ['train30.py','batch40.py','packed_records.py','environment.actual','selection/lock.json']}},'training':dict(TRAIN,epochs_executed=1,lr_schedule_epochs=10,microbatch='dynamic 1 to 8, <=8192 padded tokens per group except singleton; partial activation checkpointing',reset_base_before_each_final_SFT=weights is None,stage_status=args.source),'base_reset':weights is None,'initialization':lineage}
    identity=root/'identity.json'
    if identity.exists():
        previous=json.loads(identity.read_text())
        if previous!=opts:
            import copy
            old_io=copy.deepcopy(opts)
            old_io['files'].update({'train30.py':'ffd06808af31dec88e9e53c896922eb684a0bfebd1ee22fe58c6d9ca3cf2d79e','batch40.py':'41176285fc034f38ee9dbc71cb16542fb9559b712b5ae2ce87a4d65112541cb7'})
            assert previous==old_io and (root/'optimizer.pt').exists(), 'unexpected resume identity'
            data.dump(root/'identity-before-throughput-tuning.json',previous)
            data.dump(identity,opts)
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

    trial_file=PROJECT/'trial.json'
    trial=json.loads(trial_file.read_text()) if trial_file.exists() else None
    if trial:assert PROJECT.name=='replay' and PROJECT.parent.name=='tuning-1356'
    def reader(name):
        result=Records(args.source)
        if trial:result.folder=pathlib.Path('/dev/shm/prism_top30-tune1356')/args.source
        result.scratch=result.folder/name
        result.scratch.mkdir(exist_ok=True)
        return result
    proc=processor();records=reader('current');model=lora_model()
    input_pool=ThreadPoolExecutor(max_workers=1)
    input_records=reader('prefetch')
    input_processor=processor()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(params)==504 and sum(p.numel() for p in params.values())==43646976
    param_bytes=sum(p.numel()*p.element_size() for p in params.values())
    # The target module list comes from the original language-only trainer.
    # Verify exact tensor identity before handing parameters to the optimizer.
    if weights is not None:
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
    assert bool(parent_witness.count_nonzero()) == (weights is not None)
    data.dump(root/'parent_verified.json',dict(lineage,matched_tensors=len(params),trainable_numel=sum(p.numel() for p in params.values())))
    print('INITIALIZATION_VERIFIED',lineage,len(params),flush=True)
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
                  'planned_max_updates':steps_epoch,'lr_schedule_total':total,'steps_per_epoch':steps_epoch,'gpu':os.environ['CUDA_VISIBLE_DEVICES'],**kwargs})

    def snapshot_state(step,early):
        opt=optimizer.state_dict()
        states={k:dict(v) for k,v in opt['state'].items()}
        opt['state']=states
        for key in ('exp_avg','exp_avg_sq'):
            buffers=to_cpu_together([v[key] for v in states.values()])
            for row,buffer in zip(states.values(),buffers):row[key]=buffer
        for row in states.values():row['step']=row['step'].detach().cpu().clone()
        return dict(step=step,trainable=dict(zip(params,to_cpu_together(list(params.values())))),
                    optimizer=opt,rng=rng(),early=dict(early))

    def save_state(step,early):
        checkpoint(state_path,snapshot_state(step,early),3*param_bytes+16*2**20)

    pending_update=None
    def finish_update():
        nonlocal pending_update
        if pending_update is not None:
            job,update=pending_update
            job.result()
            progress(committed_updates=update['step'],training_started=True,last_update=update)
            print('OPTIMIZER',json.dumps(update),flush=True)
            pending_update=None

    def encode_record(i,enc=None,source_records=None):
        b,meta=encode(proc if enc is None else enc,(records if source_records is None else source_records).get(i),TRAIN['max_length']);x=data.INDEX[i]
        assert meta['tokens']==int(x['tokens']) and meta['supervised_tokens']==int(x['supervised'])
        return b,meta

    def prepare_input(part,i):
        input_records.use(part)
        return encode_record(i,input_processor,input_records)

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
        records.use('dev')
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
    while step < steps_epoch:
        if (step==0 or step%eval_every==0 or step==total) and early['evaluated_step']!=step:
            finish_update()
            ce=evaluate(step);best=early['best_loss'];r=early['plateau_reference'];min_delta=TRAIN['minimum_relative_dev_CE_improvement']
            early['evaluated_step']=step
            if r is None or ce < r*(1-min_delta):early.update(plateau_reference=ce,patience=0)
            else:early['patience']+=1
            save_state(step,early)
            print('DEV',step,ce,json.dumps(early),flush=True)
            progress(committed_updates=step,latest_dev_CE=ce,early=early,training_started=step>0)
        records.use(step//32)
        ids=batch_ids(step);den=int(data.INDEX['supervised'][ids].sum());assert den>0
        optimizer.zero_grad(set_to_none=True);begin=0
        if resume is not None:
            begin,last_entry=restore_micro(resume,ids)
            data.dump(root/'resume_evidence.json',{'step':step,'micro':begin,'restored_gradients':sum(g is not None for g in resume['grads'].values()),
                       'last_key':last_entry['record_key']});resume=None
        inputs={j:input_pool.submit(prepare_input,step//32,ids[j]) for j in range(begin,eb)}
        j=begin
        while j<eb:
            end=j+1
            while end<min(eb,j+8) and int(max(data.INDEX['tokens'][ids[j:end+1]]))*(end-j+1)<=8192:
                end+=1
            pairs=[inputs[k].result() for k in range(j,end)]
            before=rng()
            check_file=root/'checkpoint-gradient-test.json'
            force_recompute=check_file.exists() and not json.loads(check_file.read_bytes())['partial_enabled']
            while True:
                try:
                    batches,metas=zip(*pairs)
                    check_file=root/'checkpoint-gradient-test.json'
                    check=j==0 and not force_recompute and not check_file.exists()
                    if check:
                        control,_=backward(model,batches,metas,den,proc.tokenizer.pad_token_id,chunk_loss,force_recompute=True)
                        old_grads={n:p.grad.detach().cpu() for n,p in params.items() if p.grad is not None}
                        control_rng=rng()
                        model.zero_grad(set_to_none=True);set_rng(before)
                        repeated,_=backward(model,batches,metas,den,proc.tokenizer.pad_token_id,chunk_loss,force_recompute=True)
                        jitter=sum(float((p.grad.detach().cpu()-old_grads[n]).double().square().sum()) for n,p in params.items())
                        model.zero_grad(set_to_none=True);set_rng(before)
                    means,offload=backward(model,batches,metas,den,proc.tokenizer.pad_token_id,chunk_loss,force_recompute=force_recompute)
                    if check:
                        largest=diffsq=normsq=0.
                        assert len(old_grads)==len(params)
                        for n,g in old_grads.items():
                            delta=params[n].grad.detach().cpu()-g
                            largest=max(largest,float(delta.abs().max()))
                            diffsq+=float(delta.double().square().sum())
                            normsq+=float(g.double().square().sum())
                        relative=math.sqrt(diffsq/normsq)
                        repeat_relative=math.sqrt(jitter/normsq)
                        # Bound gradient RMS error to one BF16 epsilon and record full-recompute repeat noise.
                        enabled=relative<=float(torch.finfo(torch.bfloat16).eps) and np.allclose(means,control,rtol=1e-6,atol=1e-7)
                        if not enabled:
                            for n,p in params.items():p.grad=old_grads[n].cuda()
                            set_rng(control_rng);means=control
                        data.dump(check_file,dict(step=step,ids=[data.key(i) for i in ids[j:end]],gradient_tensors=len(old_grads),max_abs_gradient_difference=largest,relative_l2=relative,control_repeat_relative_l2=repeat_relative,relative_l2_cap=float(torch.finfo(torch.bfloat16).eps),partial_enabled=bool(enabled),full_recompute_losses=control,repeat_losses=repeated,applied_losses=means))
                        del old_grads
                except torch.OutOfMemoryError:
                    if force_recompute and end-j==1:raise
                else:break
                drain_checkpoint()
                optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                if j:
                    saved=torch.load(micro_path,map_location='cpu',weights_only=True)
                    assert saved['step']==step and saved['next_micro']==j
                    restore_micro(saved,ids);del saved
                set_rng(before)
                if force_recompute:
                    end=j+max(1,(end-j)//2)
                    pairs=pairs[:end-j]
                force_recompute=True
                print('OOM_RETRY',step,j,end,flush=True)
            entries=[dict(record_key=data.key(i),loss=float(loss),tokens=m['tokens'],supervised=m['supervised_tokens'],
                          activation_cpu_offload=offload,microbatch=end-j) for i,m,loss in zip(ids[j:end],metas,means)]
            assert all(math.isfinite(e['loss']) for e in entries)
            drain_checkpoint()
            # Before replacing last_sample.pt with gradients from a new step, its starting weights must be durable.
            finish_update()
            grads=[(n,p.grad) for n,p in params.items() if p.grad is not None]
            host_grads=dict(zip([n for n,_ in grads],to_cpu_together([g for _,g in grads])))
            payload=dict(step=step,start_micro=j,next_micro=end,entries=entries,rng=rng(),
                         grads={n:host_grads.get(n) for n in params})
            pending=(writer.submit(checkpoint,micro_path,payload,param_bytes+8*2**20),step,j,entries)
            for k in range(j,end):del inputs[k]
            j=end
            del host_grads,grads,payload,pairs,batches,metas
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
                'max_microbatch_this_update':max(e['microbatch'] for e in entries),'overlapped_sample_checkpoints':writer is not None,
                'loss':sum(x['loss']*x['supervised'] for x in entries)/den,'peak_allocated':torch.cuda.max_memory_allocated(),
                'seconds_this_invocation':time.monotonic()-started}
        assert update['adapter_B_delta']>0
        journal.execute('INSERT OR REPLACE INTO updates VALUES (?,?)',(step,json.dumps(update)));journal.commit()
        pending_update=(writer.submit(checkpoint,state_path,snapshot_state(step,early),3*param_bytes+16*2**20),update)
        if trial and step>=trial['end']:
            finish_update();input_pool.shutdown();writer.shutdown();journal.close();return
    finish_update()
    input_pool.shutdown();writer.shutdown()

    assert step==steps_epoch==info['steps']
    seen={key for key, in journal.execute("SELECT DISTINCT json_extract(payload,'$.record_key') FROM micro WHERE step < ?", (step,))}
    assert seen=={data.key(i) for i in train} and len(seen)==len(train)
    assert journal.execute('select count(*) from updates').fetchone()[0]==step
    epoch_dev=evaluate(step)
    final=root/f'epoch-1-step-{step}'
    final.mkdir(exist_ok=True)
    model.save_pretrained(final,safe_serialization=True)
    exported=load_file(str(final/'adapter_model.safetensors'),device='cpu')
    assert set(exported)=={n.replace('.default.','.') for n in params}
    assert all(torch.equal(p.detach().cpu(),exported[n.replace('.default.','.')]) for n,p in params.items())
    del exported,optimizer,model,params,witness,parent_witness
    gc.collect();torch.cuda.empty_cache()
    from peft import PeftModel
    model=PeftModel.from_pretrained(base_model(),final).eval()
    r=records.get(dev[0]);msgs,images=native(r)
    text=proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
    b={k:v.cuda() for k,v in proc(text=[text],images=images or None,return_tensors='pt').items()}
    with torch.inference_mode():out=model.generate(**b,max_new_tokens=8,do_sample=False,use_cache=True)
    new=out[0,b['input_ids'].shape[1]:].tolist();assert new
    data.dump(root/'complete.json',{'updates':step,'final_dev_CE':epoch_dev,'initialization':lineage,'selection_sha256':selection,'train_N':len(train),'dev_N':len(dev),'unique_train_seen':len(seen),'epoch':1,'stop_reason':'exact_epoch_boundary',
              'optimizer_checkpoint':str(state_path.relative_to(PROJECT)),
              'adapter':str(final.relative_to(PROJECT)),'adapter_sha256':data.sha_file(final/'adapter_model.safetensors'),
              'reload_inference':{'record_key':data.key(dev[0]),'new_token_ids':new,'generated_code_executed':False}})
    micro_path.unlink(missing_ok=True)
    journal.close();print('SFT_COMPLETE',step,early['stop'],flush=True)


if __name__=='__main__':main()
