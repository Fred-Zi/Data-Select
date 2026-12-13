"""One GPU, native Qwen conversations, atomic block commits and resumable training."""
import contextlib, hashlib, io, json, math, os, random, struct, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,get_cosine_schedule_with_warmup
from peft import LoraConfig,PeftModel,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
import re

R=Path(os.environ.get('TIVE_RUN_ROOT',Path(__file__).resolve().parents[1]));os.chdir(R)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,val):
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.temp')
    tmp.write_text(json.dumps(val,allow_nan=False));tmp.replace(path)
def unpack(path):
    with path.open('rb') as f:
        assert f.read(6)==b'TIVE01'
        while head:=f.read(16):
            i,m,b=struct.unpack('<QII',head)
            row=json.loads(zlib.decompress(f.read(m)));blob=f.read(b);assert len(blob)==b
            yield i,row,blob
def prep(row,blob,p):
    msgs=[];images=0
    for msg in row['messages']:
        parts=[]
        for s in re.split(r'(<image>)',msg['content']):
            if s=='<image>':
                assert msg['role']=='user'
                parts.append(dict(type='image'));images+=1
            elif s:parts.append(dict(type='text',text=s))
        msgs.append(dict(role=msg['role'],content=parts))
    assert images==1 and msgs[-1]['role']=='assistant'
    pre=p.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True)
    full=p.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
    assert full==pre+row['messages'][-1]['content']+'<|im_end|>\n'
    prefix,whole=p.tokenizer([pre,full],add_special_tokens=False,verbose=False).input_ids
    assert whole[:len(prefix)]==prefix
    with Image.open(io.BytesIO(blob)) as im:x=p(text=full,images=[im.convert('RGB')],return_tensors='pt')
    ids=x.input_ids[0];vis=int(x.image_grid_thw[0].prod())//(p.image_processor.merge_size**2)
    assert int((ids==p.image_token_id).sum())==vis and len(ids)==len(whole)+vis-1
    gt=len(whole)-len(prefix)-1;start=len(ids)-gt-1
    assert 0<gt and len(ids)<=32768 and ids[-2].item()==p.tokenizer.convert_tokens_to_ids('<|im_end|>') and start>0
    return x,start,gt
def loss(entry,base):
    x,start,n=entry;x=x.to('cuda')
    h=base.model(**x,use_cache=False,return_dict=True).last_hidden_state[0,start-1:start-1+n]
    targets=x.input_ids[0,start:start+n]
    def ce(h,t):return F.cross_entropy(base.lm_head(h).float(),t,reduction='sum')
    return torch.stack([checkpoint(ce,hh,tt,use_reentrant=False) if torch.is_grad_enabled() else ce(hh,tt)
                        for hh,tt in zip(h.split(128),targets.split(128))]).sum()
def offload(entry,ptrs):
    if entry[0]['input_ids'].numel()<12000:return contextlib.nullcontext()
    def pack(x):
        if x.is_cuda and x.numel()*x.element_size()>=1048576 and x.untyped_storage().data_ptr() not in ptrs:return x.detach().cpu(),x.device
        return x
    def restore(x):return x[0].to(x[1]) if isinstance(x,tuple) else x
    return torch.autograd.graph.saved_tensors_hooks(pack,restore)
def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def init(stage):
    seed()
    model_dir=os.environ.get('TIVE_MODEL_DIR', 'models')
    p=AutoProcessor.from_pretrained(model_dir,local_files_only=True,use_fast=True)
    p.image_processor.size={'shortest_edge':65536,'longest_edge':1048576}
    base=Qwen3VLForConditionalGeneration.from_pretrained(model_dir,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
    base.config.use_cache=False
    matcher=r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
    if stage=='features' or stage=='dev':
        parent='warm' if stage=='features' else 'final'
        model=PeftModel.from_pretrained(base,'adapters/'+parent,is_trainable=False)
        model.eval()
        if stage=='features':
            for name,param in model.named_parameters():param.requires_grad_('lora_' in name and '.self_attn.' in name)
            assert sum(v.requires_grad for v in model.parameters())==36*4*2
            # Enable decoder activation checkpointing while preserving deterministic scoring.
            model.train()
            assert not base.config.text_config.attention_dropout
            for mod in model.modules():
                if isinstance(mod,torch.nn.Dropout):mod.eval()
    else:
        model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules=matcher,task_type='CAUSAL_LM'))
        assert sum(v.requires_grad for v in model.parameters())==36*7*2
        model.train()
    if stage!='dev':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return p,model,base
def waitfile(path):
    while not path.is_file():time.sleep(3)
def main(stage, block_reader=None):
    cfg=json.loads(Path('configs/run.json').read_text())
    orderpath=Path('manifests')/(stage+'.npy')
    order=np.load(orderpath);blocks=math.ceil(len(order)/128);params_sha=sha(orderpath)
    dest=Path('results' if block_reader else 'outputs')/stage;dest.mkdir(parents=True,exist_ok=True)
    ack=Path('acks')/stage;ack.mkdir(parents=True,exist_ok=True)
    finished=dest/'done.json'
    if finished.exists():assert json.loads(finished.read_text())['order']==params_sha;return
    p,model,base=init(stage);params=[v for v in model.parameters() if v.requires_grad]
    ptrs={v.untyped_storage().data_ptr() for v in model.parameters()}
    train=stage in ('warm','final','smoke')
    state=Path('state')/(stage+'.pt');state.parent.mkdir(exist_ok=True)
    first=0;identity=[params_sha,sha(Path('configs/run.json')),sha(Path(__file__))]
    if train:
        optimizer=torch.optim.AdamW(params,lr=cfg['warm_lr'] if stage=='warm' else cfg['lr'],weight_decay=0.)
        steps=math.ceil(len(order)/16);sched=get_cosine_schedule_with_warmup(optimizer,min(math.ceil(steps*.03),steps-1),steps)
        if state.exists():
            ck=torch.load(state,map_location='cpu',weights_only=False);assert ck['identity']==identity
            set_peft_model_state_dict(model,ck['adapter']);optimizer.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
            torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['gpu'])
            first=ck['next'];old=f'{first-1:06d}';atomic(dest/(old+'.json'),ck['event']);atomic(ack/(old+'.json'),{'order':params_sha,'sha256':sha(dest/(old+'.json')),'count':sum(len(v['ids']) for v in ck['event']['steps'])});del ck
    if stage=='features':
        import fast_jl
        atomic(dest/'parameters.json',dict(projection_dim=8192,seed=0,input_dimensions=sum(v.numel() for v in params),
           tensors=[n for n,v in model.named_parameters() if v.requires_grad],reference_sha256=sha(Path('adapters/warm/adapter_model.safetensors'))))
        sms=torch.cuda.get_device_properties(0).multi_processor_count
        def project(flat):return fast_jl.project_rademacher_8(flat.contiguous(),8192,0,sms)
        test=torch.arange(2048,device='cuda',dtype=torch.float32).remainder(7)[None,:]
        one=project(test);two=project(torch.cat([test,test]))
        assert torch.allclose(one,two[:1]) and torch.allclose(one,two[1:])
    for block in range(first,blocks):
        name=f'{block:06d}';record=dest/(name+('.npz' if stage=='features' else '.json'));receipt=ack/(name+'.json')
        if not train and receipt.exists():continue
        expected=order[block*128:(block+1)*128]
        if block_reader is None:
            inp=Path('inbox')/stage/(name+'.pack');waitfile(inp)
            items=list(unpack(inp))
        else:
            items=list(block_reader(expected))
        assert np.array_equal(expected,[i for i,_,_ in items])
        start=time.monotonic();events=[];grads=[];norms=[]
        if train:
            for j in range(0,len(items),16):
                group=items[j:j+16];prepared=[prep(row,data,p) for _,row,data in group];tokens=sum(e[2] for e in prepared)
                values=[];optimizer.zero_grad(set_to_none=True)
                for e in prepared:
                    with offload(e,ptrs):
                        l=loss(e,base);(l/tokens).backward()
                    values.append(float(l.detach()));del l
                lr=optimizer.param_groups[0]['lr'];g=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));optimizer.step();sched.step()
                events.append(dict(keys=[r['key'] for _,r,_ in group],ids=[i for i,_,_ in group],nll=sum(values)/tokens,grad_norm=g,gt=tokens,lr=lr))
                print(stage,block,j,'loss',events[-1]['nll'],'grad',g,flush=True)
            event=dict(order=params_sha,block=block,seconds=time.monotonic()-start,steps=events)
            tmp=state.with_suffix('.temp');torch.save(dict(identity=identity,next=block+1,event=event,adapter=get_peft_model_state_dict(model),
                    opt=optimizer.state_dict(),sched=sched.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),tmp);os.replace(tmp,state)
            atomic(record,event)
        elif stage=='features':
            # Fixed-width rows are committed individually. A torn tail is safely replayed.
            partial=record.with_suffix('.partial');row_bytes=8192*4+12
            with partial.open('a+b') as f:
                f.seek(0,2);complete,tail=divmod(f.tell(),row_bytes)
                if tail:f.truncate(complete*row_bytes)
                assert complete<=len(items)
                f.seek(0)
                for want in expected[:complete]:
                    idx,norm=struct.unpack('<Qf',f.read(12));assert idx==want
                    grads.append(np.frombuffer(f.read(8192*4),dtype='<f4'));norms.append(norm)
                f.seek(0,2)
                for i,row,data in items[complete:]:
                    e=prep(row,data,p);model.zero_grad(set_to_none=True)
                    with offload(e,ptrs):(loss(e,base)/e[2]).backward()
                    flat=torch.cat([v.grad.reshape(-1).float() for v in params]).unsqueeze(0);norm=float(flat.norm())
                    vec=project(flat).float().cpu().numpy()[0];assert np.isfinite(vec).all() and math.isfinite(norm)
                    f.write(struct.pack('<Qf',i,norm)+vec.astype('<f4',copy=False).tobytes());f.flush()
                    grads.append(vec);norms.append(norm);del flat
            tmp=record.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez(f,ids=expected,gradient=np.stack(grads),norm=np.asarray(norms,dtype=np.float32))
            tmp.replace(record);partial.unlink()
        else:
            with torch.inference_mode():
                for i,row,data in items:
                    e=prep(row,data,p);events.append(dict(id=i,key=row['key'],tokens=e[2],loss_sum=float(loss(e,base))))
            atomic(record,events)
        atomic(receipt,{'order':params_sha,'sha256':sha(record),'count':len(items)})
    if train:
        dst=Path('adapters')/stage;dst.mkdir(exist_ok=True,parents=True);model.save_pretrained(dst,safe_serialization=True)
        adapter=sha(dst/'adapter_model.safetensors')
    else:adapter=None
    atomic(finished,dict(stage=stage,order=params_sha,n=len(order),blocks=blocks,adapter=adapter,peak_gpu=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main(sys.argv[1])
