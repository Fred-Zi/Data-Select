"""COINCIDE-Qwen3 feasibility, explicitly substitutes the original TinyLLaVA proxy."""
import ast
import importlib.util
import json
import logging
import os
from pathlib import Path
import runpy
import sys
import time
import numpy as np
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from baseline_smoke_features_20261104 import OUT,MODEL,encode
from image_budget import configure
from runtime import atomic_json

sys.path.insert(0,str(OUT/'vendor'))
import faiss
REF=Path('/storage/zjs/code/selection_v2/references/COINCIDE/COINCIDE_cluster/tinyllava/eval/score/coincide')

def load(file,name):
    spec=importlib.util.spec_from_file_location(name,file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    torch.set_num_threads(4);faiss.omp_set_num_threads(4);started=time.time()
    samples=json.loads((OUT/'manifest.json').read_text())['examples'];samples=[s for s in samples if s['images']]
    processor=configure(AutoProcessor.from_pretrained(MODEL,local_files_only=True))
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    layers=[3,7,11,15,19];vectors=[];ids=[];metadata=[]
    for sample in samples:
        full=encode(processor,sample,True);tokens=full['input_ids'][0].numpy();assert len(tokens)<=4096
        visual=np.flatnonzero(tokens==model.config.image_token_id)
        text=np.array([i for i,t in enumerate(tokens) if i>min(visual) and t not in set(processor.tokenizer.all_special_ids)])
        assert len(visual)>0 and len(text)>0
        capture={};handles=[]
        for layer in layers:
            def hook(mod,args,output,layer=layer):
                x=args[0][0].float()
                v=torch.nn.functional.normalize(x[visual].mean(0).tanh(),dim=0)
                t=torch.nn.functional.normalize(x[text].mean(0).tanh(),dim=0)
                capture[layer]=torch.cat([v,t]).cpu().numpy()/np.sqrt(2*len(layers))
            handles.append(model.model.language_model.layers[layer].self_attn.o_proj.register_forward_hook(hook))
        try:
            with torch.inference_mode():model.model(**full.to('cuda'),use_cache=False)
        finally:
            for h in handles:h.remove()
        vector=np.concatenate([capture[layer] for layer in layers]);assert np.isfinite(vector).all()
        vectors.append(vector);ids.append(sample['id']);metadata.append(dict(id=sample['id'],vision_tokens=len(visual),text_tokens=len(text)))
    np.savez_compressed(OUT/'coincide_features.npz',ids=ids,features=np.stack(vectors))
    cluster=load(REF/'clustering.py','official_coincide_clustering');prune=load(REF/'cluster_wise_prune.py','official_coincide_prune')
    results={};lookup={s['id']:s for s in samples};features=np.stack(vectors)
    for dataset in ['janus','vinci']:
        mask=np.array([lookup[i]['dataset']==dataset for i in ids]);x=features[mask].astype(np.float32);dids=np.array(ids)[mask]
        work=OUT/('coincide_'+dataset);work.mkdir(exist_ok=True);np.save(work/'features.npy',x)
        # CPU FAISS runs the same spherical K-means; original helper assumes GPU
        # even when CUDA is unavailable and unconditionally converts its index.
        old=torch.cuda.is_available;torch.cuda.is_available=lambda:False
        had=hasattr(faiss,'index_gpu_to_cpu');old_convert=getattr(faiss,'index_gpu_to_cpu',None)
        faiss.index_gpu_to_cpu=lambda index:index
        try:
            cluster.compute_centroids(x,ncentroids=4,niter=50,seed=1234,Kmeans_with_cos_dist=True,
                save_folder=str(work),logger=logging.getLogger('coincide_smoke'),verbose=False)
        finally:
            torch.cuda.is_available=old
            if had:faiss.index_gpu_to_cpu=old_convert
            else:del faiss.index_gpu_to_cpu
        # Only adapt feature-size constants: five*(vision4096+text4096).
        source=(REF/'cluster_transferability.py').read_text().replace('4096','8192').replace('2048','4096')
        script=work/'cluster_transferability_qwen_dimensions.py';script.write_text(source)
        argv=sys.argv.copy()
        try:
            sys.argv=[str(script),'--centroid_embed_path',str(work/'kmeans_centroids.npy'),
                '--transferability_path',str(work/'transfer.npy'),'--knn_path',str(work/'knn'),'--k','3']
            runpy.run_path(str(script),run_name='__main__')
        finally:sys.argv=argv
        transfer=np.load(work/'transfer.npy');labels=np.load(work/'nearest_cent.npy')
        finite=bool(np.isfinite(transfer).all());kernel_checks=[]
        for label in np.unique(labels):
            members=np.flatnonzero(labels==label);tx=torch.tensor(x[members],device='cuda',dtype=torch.float64)
            kernel=prune.gaussian_kernel(tx,tx,1.0);chosen=prune.greedy_mmd_selection(kernel,1)
            assert len(chosen)==1 and torch.isfinite(kernel).all()
            kernel_checks.append(dict(cluster=int(label),members=len(members),first_prototype=int(dids[members[chosen[0]]])))
        selected_ids=[];error=None
        if finite:
            try:
                argv=sys.argv.copy();sys.argv=[str(REF/'cluster_wise_prune.py'),'--embedding_path',str(work/'features.npy'),
                    '--cluster_path',str(work/'nearest_cent.npy'),'--transfer_path',str(work/'transfer.npy'),
                    '--fraction','.1','--temp','.1','--output_indices_path',str(work/'selected.npy')]
                runpy.run_path(str(REF/'cluster_wise_prune.py'),run_name='__main__')
                selected_ids=dids[np.load(work/'selected.npy')].tolist()
            except Exception as exc:error=repr(exc)
            finally:sys.argv=argv
        results[dataset]=dict(state='passed_adapted' if finite and not error and len(selected_ids)==int(.1*len(x)) else 'failed_validity_gate',
            supported=len(x),clusters=4,transfer_nonfinite=int((~np.isfinite(transfer)).sum()),
            selected_ids=selected_ids,error=error,mmd_kernel_checks=kernel_checks,
            adaptations=['Qwen3VL8B proxy replaces TinyLLaVA2B; same zero-index layers3,7,11,15,19',
                'native visual indices and non-special text after first image, full answer included; no fixed729 slots',
                'CPU FAISS spherical Kmeans4 clusters for tiny smoke; dimensions adjusted; original transfer mask>0.9 and MMD unchanged'])
        atomic_json(OUT/'coincide_status.json',dict(state='running',datasets=results))
    atomic_json(OUT/'coincide_status.json',dict(state='completed',datasets=results,feature_rows=metadata,seconds=time.time()-started,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        caveat='Architecture-adapted algorithm smoke, not original TinyLLaVA proxy replication or full-pool quality evidence'))

if __name__=='__main__':main()
