"""CPU selectors on real GPU features, including original DataTailor arithmetic."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer
from adapter import image_placeholder_spans
from baselines import prism_scores
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_smoke_20261104')
REF=Path('/storage/zjs/code/selection_v2/references')

def instruction_length(sample,tokenizer):
    messages=sample['messages'][:-1]
    bindings=image_placeholder_spans(messages,len(sample['images']))
    count=0
    for message,spans in zip(messages,bindings):
        if message['role']!='user':continue
        text=message['content']
        for start,end in reversed(spans):text=text[:start]+text[end:]
        count+=len(tokenizer.encode(text,add_special_tokens=False))
    return count

def load(file,name):
    spec=importlib.util.spec_from_file_location(name,file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

class MetadataAdapter(ast.NodeTransformer):
    def __init__(self,starts,ends,n):self.starts,self.ends,self.n=starts,ends,n
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ['st','mix_st']:node.value=ast.parse(repr(self.starts),mode='eval').body
            if name in ['ed','mix_ed']:node.value=ast.parse(repr(self.ends),mode='eval').body
            if name=='ratio':node.value=ast.Constant(.1)
        return node
    def visit_Constant(self,node):
        if type(node.value) is int and node.value==665298:return ast.copy_location(ast.Constant(self.n),node)
        if type(node.value) is int and node.value==12:return ast.copy_location(ast.Constant(len(self.starts)),node)
        return node

def main():
    torch.set_num_threads(4);started=time.time()
    samples=json.loads((OUT/'manifest.json').read_text())['examples'];lookup={s['id']:s for s in samples}
    rows=json.loads((OUT/'features_status.json').read_text())['results'];scores={r['id']:r for r in rows};assert all(r['state']=='passed' for r in rows)
    tokenizer=AutoTokenizer.from_pretrained('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True)
    scal=load(REF/'ScalSelect/scripts/cur.py','official_scal_cur')
    allresults={};rng=np.random.default_rng(42)
    for dataset in ['janus','vinci']:
        selected=[s for s in samples if s['dataset']==dataset];n=len(selected);budget=int(n*.1);ids=[s['id'] for s in selected]
        userlen=[instruction_length(s,tokenizer) for s in selected]
        result=dict(total=n,budget=budget,split='train',scope='feasibility rankings only; directions are explicit smoke settings, not a reproduced PRISM result')
        result['Random']=dict(state='passed',selected_ids=[ids[i] for i in rng.choice(n,budget,replace=False)])
        for method,values,descending in [('Length',userlen,True),('Perplexity',[scores[i]['perplexity'] for i in ids],False),
                                         ('EL2N',[scores[i]['el2n_mean_token'] for i in ids],True)]:
            order=np.argsort(-np.array(values) if descending else values,kind='stable')
            result[method]=dict(state='passed',selected_ids=[ids[i] for i in order[:budget]],scores={str(i):float(v) for i,v in zip(ids,values)},
                direction='descending' if descending else 'ascending')
        for method,file in [('PRISM','prism'),('ScalSelect','scal')]:
            data=np.load(OUT/(file+'_features.npz'));mask=np.array([lookup[int(i)]['dataset']==dataset for i in data['ids']]);mids=data['ids'][mask];x=data['features'][mask].astype(np.float64)
            k=max(1,int(len(x)*.1))
            if method=='PRISM':
                vals=prism_scores(x);order=np.argsort(vals,kind='stable');extra=dict(version='arXiv2502.12119v5 corpus-mean centering',implementation='bounded exact aggregate, not local v3 per-vector Pearson')
                z=x-x.mean(0);z/=np.linalg.norm(z,axis=1,keepdims=True)
                reference=((z@z.T).sum(1)-1)/(len(z)-1)
                err=float(np.max(np.abs(vals-reference)));assert err<1e-9;extra['explicit_pairwise_max_error']=err
            else:
                official=scal.cur_row_selection(x,mids.tolist());order=np.array([list(mids).index(v['sample_id']) for v in official['sample_scores']]);vals=np.zeros(len(x))
                for v in official['sample_scores']:vals[list(mids).index(v['sample_id'])]=v['importance']
                extra=dict(k=official['k'],implementation='unmodified official dense-SVD CUR on Qwen3-adapted representations')
            assert np.isfinite(vals).all()
            result[method]=dict(state='passed_adapted',native_supported=len(x),unsupported_ids=[i for i in ids if i not in mids],
                selected_ids=[int(mids[i]) for i in order[:k]],native_supported_budget=k,
                budget_note='10% of supported smoke subset, floor with min1 for nonempty probe; not formal global10% selection',**extra)
            if method=='PRISM':
                # Appendix Table3 gives diagnostics, not quantitative comparator rows.
                y=x/np.linalg.norm(x,axis=1,keepdims=True);raw=(y@y.sum(0)-1)/(len(y)-1)
                _,s,vt=np.linalg.svd(x-x.mean(0),full_matrices=False)
                residual=x-x.mean(0);residual-=np.outer(residual@vt[0],vt[0]);residual/=np.maximum(np.linalg.norm(residual,axis=1,keepdims=True),1e-12)
                centered=x-x.mean(0);dist=np.square(centered[:,None]-centered[None,:]).sum(-1)
                far=[int(np.argmax(np.linalg.norm(centered,axis=1)))];nearest=dist[far[0]].copy()
                while len(far)<k:
                    nearest[far]=-1;i=int(np.argmax(nearest));far.append(i);nearest=np.minimum(nearest,dist[i])
                white=(centered@vt.T)/np.maximum(s,1e-6);white/=np.maximum(np.linalg.norm(white,axis=1,keepdims=True),1e-12)
                diag=dict(raw_cosine=raw,top_pc1_cosine=(residual@residual.sum(0)-1)/(len(x)-1),
                          whitening_rank_clipped_cosine=(white@white.sum(0)-1)/(len(x)-1))
                result['appendix_geometry_diagnostics']={name:dict(finite=bool(np.isfinite(v).all()),selected_ids=[int(mids[i]) for i in np.argsort(v)[:k]]) for name,v in diag.items()}
                result['appendix_geometry_diagnostics']['centered_farthest']=dict(selected_ids=[int(mids[i]) for i in far])
        # Run original DataTailor arithmetic after changing ONLY corpus metadata.
        # Keep NaNs and native floor rounding visible rather than silently fixing them.
        grouped=sorted(selected,key=lambda s:(s['task'],s['id']));dids=[s['id'] for s in grouped]
        work=OUT/('datatailor_'+dataset);work.mkdir(exist_ok=True)
        data=np.load(OUT/'datatailor_features.npz');features={int(i):v for i,v in zip(data['ids'],data['features'])}
        torch.save(torch.tensor(np.stack([features[i] for i in dids])),work/'total_global_llava665k_hidden_state.pt')
        for key,col in [('informativeness','datatailor_entropy'),('tau','datatailor_tau')]:torch.save(torch.tensor([scores[i][col] for i in dids]),work/(key+'.pt'))
        atomic_json(work/'llava_v1_5_mix665k.json',[dict(id=s['id'],conversations=s['messages']) for s in grouped])
        starts=[];ends=[]
        for i,s in enumerate(grouped):
            if i==0 or s['task']!=grouped[i-1]['task']:starts.append(i)
            if i==len(grouped)-1 or s['task']!=grouped[i+1]['task']:ends.append(i)
        stages=[]
        for file in ['make_clustering.py','relationship_value_calculation.py','datatailor_selector.py']:
            tree=MetadataAdapter(starts,ends,len(grouped)).visit(ast.parse((REF/'DataTailor'/file).read_text()));ast.fix_missing_locations(tree)
            adapted=work/file;adapted.write_text(ast.unparse(tree)+'\n')
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            proc=subprocess.run([sys.executable,str(adapted)],cwd=work,env=env,capture_output=True,text=True,timeout=180)
            (work/(file+'.log')).write_text(proc.stdout+'\n'+proc.stderr)
            stages.append(dict(file=file,returncode=proc.returncode,tail=(proc.stdout+'\n'+proc.stderr)[-700:]))
            if proc.returncode:break
        finite={}
        for key in ['informativeness','tau','representativeness','uniqueness']:
            file=work/(key+'.pt')
            if file.exists():a=torch.load(file,weights_only=True);finite[key]=dict(total=a.numel(),nonfinite=int((~torch.isfinite(a)).sum()))
        subset=work/'llava_v1_5_mix665k_0.15_final.json';native_ids=[s['id'] for s in json.loads(subset.read_text())] if subset.exists() else []
        valid=all(s['returncode']==0 for s in stages) and len(stages)==3 and not any(v['nonfinite'] for v in finite.values()) and len(native_ids)==budget
        result['DataTailor']=dict(state='passed_adapted' if valid else 'failed_validity_gate',stages=stages,finite=finite,
            selected_ids=native_ids,target_budget=budget,native_selected_count=len(native_ids),
            adaptation='actual native tasks replace LLaVA hardcoded boundaries; N20 replaces665298; ratio .1; original arithmetic, Ward .1 and floor unchanged',
            caveat='Qwen3 base feature trajectory differs from original trained LLaVA; no approximation or singleton/rounding fix hidden')
        allresults[dataset]=result
        atomic_json(OUT/'selectors_status.json',dict(state='running',datasets=allresults))
    atomic_json(OUT/'selectors_status.json',dict(state='completed',datasets=allresults,seconds=time.time()-started,
        no_formal_training_ids_replaced=True,no_performance_claim=True))

if __name__=='__main__':main()
