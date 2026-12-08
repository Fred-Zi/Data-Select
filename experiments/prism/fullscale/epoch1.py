"""PRISM selected-only LoRA training with sample-boundary recovery and exact epoch export."""
from collections import deque
from contextlib import nullcontext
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
from prism_sft_data import TRAIN
from prism_sft_batch import backward, NO_RECOMPUTE_LIMIT
from cohort20 import catalog
from packed_records import PackedRecords
from safetensors.torch import load_file

OUTPUT = data.ROOT/'output'
PRISM_VARIANT = 'PRISM-v5-Vinci20-epoch1-then-JanusVisual20-epoch1'

sys.path.insert(0,str(data.ROOT/'v2'))
from runtime import base_model, chunk_loss, encode, lora_model, native, processor

PRE_BATCH_TRAINER_SHA256 = '078ba585f0b15bd261849df9b44c918d08f500f757b4887b422ba0992cb05df4'


class FileWriter:
    # PyTorch's legacy direct-fd write holds the GIL during storage writes.
    # Its generic file interface delegates writes to Python FileIO, which releases it.
    def __init__(self, file):
        self.write=file.write
        self.flush=file.flush

def checkpoint(path,obj,max_bytes):
    data.guard(data.ROOT,max_bytes+64*2**20)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb',buffering=0) as f:
        torch.save(obj,FileWriter(f),_use_new_zipfile_serialization=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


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
    def device_owners():
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        return [pid.strip() for gpu,pid in (row.split(',') for row in rows.splitlines())
                if gpu.strip()==os.environ['CUDA_VISIBLE_DEVICES']]
    if device_owners():raise SystemExit(75)
    torch.empty(1,device='cuda')
    # NVML reports host PIDs on AutoDL while os.getpid() is in the container namespace.
    # After acquiring our context on the initially idle GPU, ours must be the sole owner.
    if len(device_owners())!=1:raise SystemExit(75)
    torch.manual_seed(42);torch.set_num_threads(4);data.verify_frozen()
    train,dev,selection=catalog(args.source)
    root=OUTPUT/args.source
    checks=data.ROOT/'packs'/args.source/'SHA256SUMS'
    assert checks.is_file()
    from_base=args.source=='VinciCoder'
    lineage={'base_revision':data.LOCK['Qwen']['revision'],'optimizer':'fresh AdamW','scheduler':'fresh source schedule'}
    if not from_base:
        parent=json.loads((OUTPUT/'VinciCoder'/'complete.json').read_text())
        assert parent['epoch']==1 and parent['unique_train_seen']==parent['train_N']==273646
        assert parent['updates']==17103 and parent['stop_reason']=='exact_epoch_boundary'
        weights=data.ROOT/parent['adapter']/'adapter_model.safetensors'
        assert data.sha_file(weights)==parent['adapter_sha256']
        lineage.update(adapter=parent['adapter'],sha256=parent['adapter_sha256'],step=parent['updates'],selected_sha256=parent['selection_sha256'])
    root.mkdir(parents=True,exist_ok=True)
    lease=(root/'run.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.pilot and (root/'complete.json').exists():return
    files=['actual_environment.lock','fullscale/epoch1.py','fullscale/cohort20.py','fullscale/packed_records.py',str(checks.relative_to(data.ROOT)),'fullscale/prism_sft_data.py','fullscale/prism_data.py','v2/runtime.py','scripts/common.py',
           'configs/fullscale/run.json','configs/run.json','configs/fullscale/prism.json','environment.lock','source_lock.json']
    if not args.pilot:
        files.extend(['fullscale/selection_contract.py','configs/fullscale/selection.json','fullscale/prism_sft_batch.py'])
    opts={'source':args.source,'pilot_unranked':args.pilot,'selection_sha256':selection,
          'variant':data.CFG['variant'] if args.pilot else PRISM_VARIANT,'frozen_index_sha256':data.REPORT['sample_index_sha256'],
          'train_ids_sha256':hashlib.sha256(train.tobytes()).hexdigest(),'dev_ids_sha256':hashlib.sha256(dev.tobytes()).hexdigest(),
          'files':{p:data.sha_file(data.ROOT/p) for p in files},'training':dict(TRAIN,reset_base_before_each_final_SFT=from_base,actual_epochs=1,stage_status='20 percent exact epoch'),'base_reset':from_base,'initialization':lineage}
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

    proc=processor();records=PackedRecords(args.source);model=lora_model()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(params)==504 and sum(p.numel() for p in params.values())==43646976
    param_bytes=sum(p.numel()*p.element_size() for p in params.values())
    # The target module list comes from the original language-only trainer.
    # Verify exact tensor identity before handing parameters to the optimizer.
    if not from_base:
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
    assert bool(parent_witness.count_nonzero())!=from_base
    data.dump(root/'parent_verified.json',dict(lineage,trainable_numel=sum(p.numel() for p in params.values())))
    print('INITIALIZATION_VERIFIED',args.source,lineage,flush=True)
    optimizer=torch.optim.AdamW(params.values(),lr=TRAIN['lr'],betas=tuple(TRAIN['betas']),eps=TRAIN['eps'],weight_decay=TRAIN['weight_decay'])
    journal=sqlite3.connect(root/'samples.sqlite');journal.execute('PRAGMA synchronous=FULL')
    journal.execute('CREATE TABLE IF NOT EXISTS micro (step INTEGER, idx INTEGER, payload TEXT, PRIMARY KEY(step,idx))')
    journal.execute('CREATE TABLE IF NOT EXISTS dev (step INTEGER, key TEXT, loss REAL, tokens INTEGER, PRIMARY KEY(step,key))')
    journal.execute('CREATE TABLE IF NOT EXISTS updates (step INTEGER PRIMARY KEY, payload TEXT)');journal.commit()
    state_path=root/'optimizer.pt';micro_path=root/'last_sample.pt'
    writer=ThreadPoolExecutor(max_workers=1) if not args.pilot else None
    pending=deque()

    def progress(**kwargs):
        data.dump(root/'progress.json',{'source':args.source,'pilot_unranked':args.pilot,'selected_N':len(train),'dev_N':len(dev),
                  'planned_max_updates':steps_epoch,'lr_schedule_total':total,'steps_per_epoch':steps_epoch,'gpu':os.environ['CUDA_VISIBLE_DEVICES'],**kwargs})

    def save_state(step,early,after=None):
        opt=optimizer.state_dict()
        # AdamW keeps its scalar step on CPU. Reuse one contiguous GPU staging
        # tensor for the parameter and moment copies. Synchronize once per state.
        trainable = copy_flat(list(params.values()), state_buffers[0])
        copied = dict(zip(params, trainable))
        keys=opt['param_groups'][0]['params']
        assert len(opt['param_groups'])==1 and len(keys)==len(params)
        states=[opt['state'][k] for k in keys] if opt['state'] else []
        for key, buf in zip(('exp_avg','exp_avg_sq'), state_buffers[1:]):
            if states:
                assert len(states)==len(params)
                moments = copy_flat([st[key] for st in states], buf)
                # Copy dictionaries because state_dict can alias live optimizer state.
                opt['state'] = {k:{**v,key:t} for k,v,t in zip(keys,states,moments)}
                states=[opt['state'][k] for k in keys]
        event=torch.cuda.Event()
        event.record()
        snapshot={'step':step,'trainable':copied,'optimizer':opt,'rng':rng(),'early':dict(early)}
        def persist():
            event.synchronize()
            checkpoint(state_path,snapshot,3*param_bytes+16*2**20)
            if after is not None:
                after()
        if after is None:
            persist()
            return None
        return writer.submit(persist)

    def encode_record(i):
        b,meta=encode(proc,records.get(i),TRAIN['max_length']);x=data.INDEX[i]
        assert meta['tokens']==int(x['tokens']) and meta['supervised_tokens']==int(x['supervised'])
        return b,meta

    # The CPU reader owns its SQLite connections. Keep one sample in flight ahead of CUDA.
    from threading import local
    reader_local=local()
    reader_pool=ThreadPoolExecutor(max_workers=1)
    cpu_proc=processor()
    def prepare(i):
        if not hasattr(reader_local,'records'):
            reader_local.records=PackedRecords(args.source)
        b,m=encode(cpu_proc,reader_local.records.get(i),TRAIN['max_length'])
        assert m['tokens']==int(data.INDEX[i]['tokens']) and m['supervised_tokens']==int(data.INDEX[i]['supervised'])
        return b,m

    assert all(p.dtype==torch.float32 for p in params.values())
    shapes=[p.shape for p in params.values()]
    sizes=[p.numel() for p in params.values()]
    flat_gpu=torch.empty(sum(sizes),dtype=torch.float32,device='cuda')
    gpu_views=[t.view(shape) for t,shape in zip(flat_gpu.split(sizes),shapes)]
    def buffer():
        flat=torch.empty_like(flat_gpu,device='cpu',pin_memory=True)
        return flat,[t.view(shape) for t,shape in zip(flat.split(sizes),shapes)]
    state_buffers=[buffer() for _ in range(3)]
    free_buffers=deque(buffer() for _ in range(3))

    @torch.no_grad()
    def copy_flat(tensors, dst):
        present=[i for i,x in enumerate(tensors) if x is not None]
        torch._foreach_copy_([gpu_views[i] for i in present],[tensors[i] for i in present])
        dst[0].copy_(flat_gpu,non_blocking=True)
        return [v if t is not None else None for v,t in zip(dst[1],tensors)]

    def save_grads(path,payload,nbytes,event):
        event.synchronize()
        checkpoint(path,payload,nbytes)

    def write_entries(step,start,entries):
        journal.executemany('INSERT OR REPLACE INTO micro VALUES (?,?,?)',
                            [(step,start+j,json.dumps(entry)) for j,entry in enumerate(entries)])
        journal.commit()

    def drain_oldest():
        future, step, idx, entry, buf = pending.popleft()
        future.result()
        write_entries(step,idx,[entry])
        free_buffers.append(buf)

    def drain_checkpoint():
        while pending:
            drain_oldest()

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
    # Remember measured device limits to avoid repeatedly attempting activations that do not fit.
    recompute_above = min(NO_RECOMPUTE_LIMIT, 1926)
    offload_above = 8192
    language_layers=model.get_base_model().model.language_model.layers
    layer_count=len(language_layers)
    assert all(type(layer).__name__=='Qwen3VLTextDecoderLayer' and hasattr(layer,'_gradient_checkpointing_func') for layer in language_layers)
    # All vision parameters and their image inputs are frozen.
    for mod in model.get_base_model().model.visual.modules():
        if hasattr(mod,'gradient_checkpointing'):
            mod.gradient_checkpointing=False

    def run_sample(batch, meta, denominator, resident, offload):
        for num, layer in enumerate(language_layers):
            layer.gradient_checkpointing=num>=resident
        inputs={k:v.cuda() for k,v in batch.items()}
        with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
            loss=chunk_loss(model,inputs)
            (loss*meta['supervised_tokens']/denominator).backward()
        return [float(loss.detach())],offload

    def verify_recompute(batch,meta,den,resident):
        # Keep the live accumulated gradients and both RNG states. Neither trial commits.
        old=[p.grad.detach().cpu() if p.grad is not None else None for p in params.values()]
        start_rng=rng()
        try:
            optimizer.zero_grad(set_to_none=True)
            baseline,_=backward(model,[batch],[meta],den,proc.tokenizer.pad_token_id,chunk_loss,
                                force_recompute=True)
            base_rng=rng()
            reference=[p.grad.detach().cpu() if p.grad is not None else None for p in params.values()]
            optimizer.zero_grad(set_to_none=True)
            set_rng(start_rng)
            for mod in model.get_base_model().model.visual.modules():
                if hasattr(mod,'gradient_checkpointing'):
                    mod.gradient_checkpointing=False
            trial,_=run_sample(batch,meta,den,resident,False)
            end_rng=rng()
            diff=total=0.
            for ref,p in zip(reference,params.values()):
                assert (ref is None)==(p.grad is None)
                if ref is not None:
                    diff+=float((ref-p.grad.detach().cpu()).square().sum())
                    total+=float(ref.square().sum())
            result=dict(tokens=meta['tokens'],resident=resident,layers=layer_count,
                        loss_delta=trial[0]-baseline[0],grad_relative_l2=math.sqrt(diff/max(total,1e-30)),
                        rng_matches=all(torch.equal(end_rng[k],base_rng[k]) for k in base_rng))
            result['passed']=abs(result['loss_delta'])<=1e-6 and result['grad_relative_l2']<=1e-5 and result['rng_matches']
        except torch.OutOfMemoryError:
            result=dict(tokens=meta['tokens'],passed=False,reason='validation_oom')
        finally:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            for p,g in zip(params.values(),old):
                p.grad=g.cuda() if g is not None else None
            set_rng(start_rng)
        data.dump(root/'recompute_validation.json',result)
        print('RECOMPUTE_VALIDATION',json.dumps(result),flush=True)
        return result['passed']

    proof_path=root/'recompute_validation.json'
    partial_verified=json.loads(proof_path.read_text())['passed'] if proof_path.exists() else None
    partial_budget=1620
    last_state=None
    while step < steps_epoch:
        if (step==0 or step%eval_every==0 or step==total) and early['evaluated_step']!=step:
            if last_state is not None:
                last_state.result()
            ce=evaluate(step);best=early['best_loss'];r=early['plateau_reference'];min_delta=TRAIN['minimum_relative_dev_CE_improvement']
            early['evaluated_step']=step
            if r is None or ce < r*(1-min_delta):early.update(plateau_reference=ce,patience=0)
            else:early['patience']+=1
            save_state(step,early)
            print('DEV',step,ce,json.dumps(early),flush=True)
            progress(committed_updates=step,latest_dev_CE=ce,early=early,training_started=step>0)
        timing={'reader':0.,'backward':0.,'queue_wait':0.,'snapshot_submit':0.,'optimizer_and_state':0.}
        ids=batch_ids(step);den=int(data.INDEX['supervised'][ids].sum());assert den>0
        optimizer.zero_grad(set_to_none=True);begin=0
        if resume is not None:
            begin,last_entry=restore_micro(resume,ids)
            data.dump(root/'resume_evidence.json',{'step':step,'micro':begin,'restored_gradients':sum(g is not None for g in resume['grads'].values()),
                       'last_key':last_entry['record_key']});resume=None
        # Each snapshot contains the complete prefix, including pending journal writes.
        # This also supports a restart from the old single-entry checkpoint format.
        prefix=[json.loads(p) for p, in journal.execute(
            'SELECT payload FROM micro WHERE step=? AND idx<? ORDER BY idx',(step,begin))]
        assert len(prefix)==begin
        next_sample=reader_pool.submit(prepare,ids[begin]) if begin<eb else None
        for j in range(begin,eb):
            i=ids[j]
            t=time.monotonic()
            batch,meta=next_sample.result()
            timing['reader']+=time.monotonic()-t
            if j+1<eb:next_sample=reader_pool.submit(prepare,ids[j+1])
            t=time.monotonic()
            before=rng()
            length = meta['tokens']
            force_recompute = args.pilot or length > recompute_above
            force_offload = length > offload_above
            if force_offload:
                resident=0
            elif force_recompute:
                resident=min(layer_count-1, max(0,int((partial_budget/length-0.12)*layer_count)))
            else:
                resident=layer_count
            if 0<resident<layer_count:
                if partial_verified is None:
                    partial_verified=verify_recompute(batch,meta,den,resident)
                if not partial_verified:
                    resident=0
            while True:
                try:
                    if partial_verified is False:
                        means,offload=backward(model,[batch],[meta],den,proc.tokenizer.pad_token_id,chunk_loss,
                                               force_recompute=resident<layer_count,force_offload=force_offload)
                    else:
                        means,offload=run_sample(batch,meta,den,resident,force_offload)
                except torch.OutOfMemoryError:
                    if resident==0 and force_offload:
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
                if resident:
                    if resident==layer_count:
                        recompute_above=min(recompute_above,length-1)
                    else:
                        partial_budget=min(partial_budget,int(0.9*length*(resident/layer_count+0.12)))
                    resident=0
                else:
                    offload_above=min(offload_above,length-1)
                    force_offload=True
                print('ACTIVATION_MEMORY_RETRY',step,j,length,recompute_above,partial_budget,offload_above,flush=True)
            entry={'record_key':data.key(i),'loss':means[0],'tokens':meta['tokens'],
                   'supervised':meta['supervised_tokens'],'activation_cpu_offload':offload,'resident_decoder_layers':resident}
            assert math.isfinite(entry['loss'])
            timing['backward']+=time.monotonic()-t
            prefix.append(entry)
            t=time.monotonic()
            if not free_buffers:
                drain_oldest()
            timing['queue_wait']+=time.monotonic()-t
            t=time.monotonic()
            buf=free_buffers.popleft()
            grads=dict(zip(params,copy_flat([p.grad for p in params.values()],buf)))
            event=torch.cuda.Event()
            event.record()
            payload={'step':step,'next_micro':j+1,'start_micro':0,'entries':list(prefix),'rng':rng(),'grads':grads}
            future=writer.submit(save_grads,micro_path,payload,param_bytes+8*2**20,event)
            pending.append((future,step,j,entry,buf))
            timing['snapshot_submit']+=time.monotonic()-t
            del payload
            seen_micro+=1
            if args.stop_after_micro and seen_micro==args.stop_after_micro:raise SystemExit(75)
            if offload:torch.cuda.empty_cache()
        t=time.monotonic()
        drain_checkpoint()
        timing['queue_wait']+=time.monotonic()-t
        t=time.monotonic()
        if last_state is not None:
            last_state.result()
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
        def report(committed=step,row=update,times=timing,clock=t):
            times['optimizer_and_state']=time.monotonic()-clock
            row['wall_timing_seconds']=times
            progress(committed_updates=committed,training_started=True,last_update=row)
            print('OPTIMIZER',json.dumps(row),flush=True)
        last_state=save_state(step,early,after=report)

    if last_state is not None:
        last_state.result()
    assert step==steps_epoch==({'JanusCode':3262,'VinciCoder':17103}[args.source])
    seen={key for key, in journal.execute("SELECT DISTINCT json_extract(payload,'$.record_key') FROM micro WHERE step < ?", (step,))}
    assert seen=={data.key(i) for i in train} and len(seen)==len(train)
    assert journal.execute('select count(*) from updates').fetchone()[0]==step
    reader_pool.shutdown();writer.shutdown()
    ce=evaluate(step)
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
    data.dump(root/'complete.json',{'updates':step,'epoch_end_dev_CE':ce,'initialization':lineage,'selection_sha256':selection,'train_N':len(train),'dev_N':len(dev),'unique_train_seen':len(seen),'epoch':1,'stop_reason':'exact_epoch_boundary',
              'optimizer_checkpoint':str(state_path.relative_to(data.ROOT)),
              'adapter':str(final.relative_to(data.ROOT)),'adapter_sha256':data.sha_file(final/'adapter_model.safetensors'),
              'reload_inference':{'record_key':data.key(dev[0]),'new_token_ids':new,'generated_code_executed':False}})
    micro_path.unlink(missing_ok=True)
    journal.close();print('SFT_COMPLETE',step,early['stop'],flush=True)


if __name__=='__main__':main()
