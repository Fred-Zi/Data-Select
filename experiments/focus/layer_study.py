"""Answer-free visual-state interventions; independent of human visibility gates.

Primary boundaries >=3 have no subsequent Qwen3-VL deepstack injection.
Early exploratory boundaries additionally substitute remaining donor deepstack.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from image_budget import configure, verify
from runtime import atomic_json

ROOT = Path('/storage/zjs/res/selection_v2/layers/nonhuman_v1')
MODEL = '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'


class Study:
    def __init__(self):
        torch.set_num_threads(4)
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
            device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
        self.processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
        self.lm=self.model.model.language_model
        self.device=next(self.model.parameters()).device

    def inputs(self, image, task):
        size=Image.open(image).size
        prompt=(f'Reproduce this chart using Python and matplotlib. Use figsize=({size[0]/100:g}, {size[1]/100:g}) and dpi=100. '
                'Match all text, colors, positions and chart type. Return only complete executable Python code.' if task=='chart' else
                f'Reproduce this screenshot as one complete HTML file with embedded CSS. Viewport {size[0]} by {size[1]}. '
                'Match exact visible text, colors and positions. Use no external assets. Return only HTML code.')
        conv=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text=self.processor.apply_chat_template(conv,tokenize=False,add_generation_prompt=True)
        x=self.processor(text=text,images=[Image.open(image).convert('RGB')],return_tensors='pt')
        verify(x)
        return x.to(self.device)

    def positions(self,x):
        return torch.where(x['input_ids'][0]==self.model.config.image_token_id)[0]

    def capture(self,x):
        states={};bundle={};pos=self.positions(x);n=x['input_ids'].shape[1]
        def cap_lm(module,args,kwargs):
            bundle['embeds']=kwargs['inputs_embeds'][:,pos].detach().clone()
            bundle['deepstack']=[v.detach().clone() for v in kwargs.get('deepstack_visual_embeds',[])]
        def cap(i):
            def hook(module,args,kwargs):
                h=args[0] if args else kwargs['hidden_states']
                states[i]=h[:,pos].detach().clone()
            return hook
        handles=[self.lm.register_forward_pre_hook(cap_lm,with_kwargs=True)]
        handles += [layer.register_forward_pre_hook(cap(i),with_kwargs=True) for i,layer in enumerate(self.lm.layers)]
        try:
            with torch.inference_mode(): out=self.model(**x,use_cache=False,logits_to_keep=1)
            logits=out.logits[:,-1].detach().clone()
        finally:
            for h in handles:h.remove()
        return dict(states=states,bundle=bundle,positions=pos,prefix=n,logits=logits)

    @contextmanager
    def patch(self, donor, layer=None, entry=False):
        handles=[];calls={'boundary':0,'entry':0}
        def patch_lm(module,args,kwargs):
            h=kwargs.get('inputs_embeds')
            if h is None or h.shape[1]<donor['prefix']:return None
            if entry:
                h=h.clone();h[:,donor['positions']]=donor['bundle']['embeds'].to(h)
                kwargs=dict(kwargs,inputs_embeds=h,
                    deepstack_visual_embeds=donor['bundle']['deepstack'])
                calls['entry']+=1
            elif layer is not None and layer<3:
                ds=list(kwargs.get('deepstack_visual_embeds',[]))
                for i in range(layer,len(ds)):ds[i]=donor['bundle']['deepstack'][i]
                kwargs=dict(kwargs,deepstack_visual_embeds=ds)
            return args,kwargs
        if entry or (layer is not None and layer<3):
            handles.append(self.lm.register_forward_pre_hook(patch_lm,with_kwargs=True))
        if layer is not None:
            def boundary(module,args,kwargs):
                h=args[0] if args else kwargs['hidden_states']
                if h.shape[1]<donor['prefix']:return None
                h=h.clone();h[:,donor['positions']]=donor['states'][layer].to(h)
                calls['boundary']+=1
                return ((h,)+args[1:],kwargs) if args else (args,dict(kwargs,hidden_states=h))
            handles.append(self.lm.layers[layer].register_forward_pre_hook(boundary,with_kwargs=True))
        try:yield calls
        finally:
            for h in handles:h.remove()

    def generate(self,x,donor=None,layer=None,max_new=2048):
        started=time.time()
        with self.patch(donor,layer=layer) if donor is not None else self.patch({},layer=None) as calls:
            with torch.inference_mode():
                y=self.model.generate(**x,do_sample=False,max_new_tokens=max_new,use_cache=True)
        tokens=y[0,x['input_ids'].shape[1]:].tolist()
        eos=self.model.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else list(eos or [])
        ended=bool(tokens and tokens[-1] in eos)
        if donor is not None and calls['boundary']!=1:raise AssertionError(f'Patch must occur once on prefill: {calls}')
        return {'text':self.processor.tokenizer.decode(tokens,skip_special_tokens=True),
                'tokens':len(tokens),'ended_eos':ended,'truncated':not ended and len(tokens)>=max_new,
                'seconds':time.time()-started,'patch_calls':calls}

    def candidate_logprob(self,x,code,span):
        tok=self.processor.tokenizer
        ids=tok(code,add_special_tokens=False,return_offsets_mapping=True)
        lo,hi=span
        selected=[i for i,(a,b) in enumerate(ids['offset_mapping']) if a<hi and b>lo]
        if not selected:raise ValueError('Empty attribute token span')
        # A fixed prompt token stream is shared by both complete candidate branches.
        p=x['input_ids'].shape[1]
        full=dict(x)
        suffix=torch.tensor([ids['input_ids']],device=self.device)
        full['input_ids']=torch.cat([x['input_ids'],suffix],dim=1)
        full['attention_mask']=torch.ones_like(full['input_ids'])
        if 'mm_token_type_ids' in full:
            full['mm_token_type_ids']=torch.cat([x['mm_token_type_ids'],torch.zeros_like(suffix)],dim=1)
        pred=torch.tensor([p+i-1 for i in selected],device=self.device)
        target=suffix[0,selected]
        with torch.inference_mode():
            logits=self.model(**full,use_cache=False,logits_to_keep=pred).logits[0].float()
            value=torch.log_softmax(logits,dim=-1).gather(1,target[:,None])[:,0].mean()
        return float(value),len(selected)


def controls(study):
    paths=Path('/storage/zjs/res/perturb_exp/charts/bar_102')
    a=study.inputs(paths/'original.png','chart');b=study.inputs(paths/'perturb_type.png','chart')
    assert torch.equal(a['input_ids'],b['input_ids']) and torch.equal(a['image_grid_thw'],b['image_grid_thw'])
    ca,cb=study.capture(a),study.capture(b)
    rows=[]
    for l in [0,1,2,6,18,30,35]:
        with study.patch(ca,layer=l) as calls:
            with torch.inference_mode(): out=study.model(**a,use_cache=False,logits_to_keep=1).logits[:,-1]
        error=float((out-ca['logits']).abs().max());assert error==0,(l,error)
        assert calls['boundary']==1
        rows.append(dict(layer=l,self_swap_max_logit_error=error))
    with study.patch(cb,entry=True) as calls:
        with torch.inference_mode(): out=study.model(**a,use_cache=False,logits_to_keep=1).logits[:,-1]
    entry_error=float((out-cb['logits']).abs().max());assert entry_error==0,entry_error
    base=study.generate(a,max_new=32);selfgen=study.generate(a,ca,18,max_new=32)
    assert base['text']==selfgen['text']
    # Verify causal shift against the ordinary shifted full logits, not only syntax.
    code='import matplotlib.pyplot as plt\nplt.title("ALPHA")\n'
    span=[code.index('ALPHA'),code.index('ALPHA')+5]
    shifted,n=study.candidate_logprob(a,code,span)
    tokenizer=study.processor.tokenizer
    tokenized=tokenizer(code,add_special_tokens=False,return_offsets_mapping=True)
    ids=torch.tensor([tokenized['input_ids']],device=study.device)
    f=dict(a,input_ids=torch.cat([a['input_ids'],ids],1))
    f['attention_mask']=torch.ones_like(f['input_ids'])
    if 'mm_token_type_ids' in f:f['mm_token_type_ids']=torch.cat([a['mm_token_type_ids'],torch.zeros_like(ids)],1)
    with torch.inference_mode(): raw=study.model(**f,use_cache=False).logits[0]
    ix=[i for i,(s,e) in enumerate(tokenized['offset_mapping']) if s<span[1] and e>span[0]]
    v=torch.log_softmax(raw[[a['input_ids'].shape[1]+i-1 for i in ix]].float(),-1)
    direct=float(v.gather(1,ids[0,ix,None]).mean())
    assert abs(shifted-direct)<1e-5,(shifted,direct)
    atomic_json(ROOT/'controls.json',dict(state='passed',self_swap=rows,entry_full_visual_max_logit_error=entry_error,
        self_swap_generation_equal=True,prefill_patch_once=True,shifted_span_max_error=abs(shifted-direct),
        human_visibility_gate_promoted=False,early_policy='remaining_donor_deepstack; early0..2 exploratory only',
        model=MODEL,scope='implementation_controls_on_historical_chart; not metric separation evidence'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['controls','generate','teacher'],required=True)
    ap.add_argument('--layer',type=int,default=-1);ap.add_argument('--limit',type=int,default=8)
    ap.add_argument('--max-new',type=int,default=2048);ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--manifest',default=str(ROOT/'pilot_manifest.json'))
    args=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    study=Study()
    if args.mode=='controls':controls(study);print('controls passed',flush=True);return
    assert json.loads((ROOT/'controls.json').read_text())['state']=='passed'
    manifest=Path(args.manifest)
    data=json.loads(manifest.read_text())['pairs']
    pairs=data[args.offset:args.offset+args.limit]
    provenance=dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        gpu_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.mode=='generate':
        run=ROOT/'generations'/('baseline' if args.layer<0 else f'layer_{args.layer:02d}')
        run.mkdir(parents=True,exist_ok=True)
        for p in pairs:
            for recipient,donor in [('a','b'),('b','a')]:
                out=run/f"{p['id']}_{recipient}.json"
                if out.exists():
                    previous=json.loads(out.read_text())
                    assert previous['max_new_tokens']==args.max_new,'Use a distinct output directory for a new generation cap'
                    assert previous['provenance']==provenance,'Cannot mix protocol versions in a resumed run'
                    continue
                x=study.inputs(p[recipient]['image'],p['task'])
                d=study.inputs(p[donor]['image'],p['task'])
                assert torch.equal(x['input_ids'],d['input_ids']) and torch.equal(x['image_grid_thw'],d['image_grid_thw'])
                cap=study.capture(d) if args.layer>=0 else None
                result=study.generate(x,cap,args.layer if args.layer>=0 else None,args.max_new)
                result.update(pair=p['id'],task=p['task'],attribute=p['attribute'],recipient=recipient,donor=donor,
                    layer=args.layer,grid=x['image_grid_thw'].tolist(),model=MODEL,
                    max_new_tokens=args.max_new,scope='controlled_synthetic_exploration',provenance=provenance,
                    code_sha256=hashlib.sha256(result['text'].encode()).hexdigest())
                atomic_json(out,result)
                print(json.dumps({k:v for k,v in result.items() if k!='text'}),flush=True)
    else:
        run=ROOT/'teacher';run.mkdir(parents=True,exist_ok=True)
        for p in pairs:
            for recipient,donor in [('a','b'),('b','a')]:
                out=run/f"{p['id']}_{recipient}.json"
                if out.exists():
                    assert json.loads(out.read_text())['provenance']==provenance,'Cannot mix teacher scan protocol versions'
                    continue
                x=study.inputs(p[recipient]['image'],p['task']);d=study.inputs(p[donor]['image'],p['task'])
                assert torch.equal(x['input_ids'],d['input_ids']) and torch.equal(x['image_grid_thw'],d['image_grid_thw'])
                cap=study.capture(d)
                codes=[Path(p[s]['code']).read_text() for s in [recipient,donor]]
                spans=[p[s]['attribute_span'] for s in [recipient,donor]]
                assert codes[0][:spans[0][0]]==codes[1][:spans[1][0]],'Mismatched candidate common prefix'
                assert codes[0][spans[0][1]:]==codes[1][spans[1][1]:],'Non-target candidate suffix mismatch'
                base=[study.candidate_logprob(x,c,s)[0] for c,s in zip(codes,spans)]
                effects=[]
                for l in range(36):
                    with study.patch(cap,layer=l):
                        scores=[study.candidate_logprob(x,c,s)[0] for c,s in zip(codes,spans)]
                    effects.append(dict(layer=l,recipient_logprob=scores[0],donor_logprob=scores[1],
                        donor_preference_change=(scores[1]-scores[0])-(base[1]-base[0])))
                atomic_json(out,dict(pair=p['id'],task=p['task'],attribute=p['attribute'],recipient=recipient,
                    baseline=base,layers=effects,provenance=provenance,scope='teacher_forced_attribute_only_not_clip_or_treebleu',
                    early_policy='remaining_donor_deepstack; early0..2 exploratory only'))
                print('teacher completed',p['id'],recipient,flush=True)


if __name__=='__main__':main()
