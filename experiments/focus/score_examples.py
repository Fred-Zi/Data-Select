"""GPU diagnostic extraction after eager equivalence; native SDPA, no NxN output."""
import json
import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

from adapter import canonical_prefill
from attention import QueryAttention
from focus import image_mapping,layer_focus,project_area,target_area
from runtime import atomic_json
from image_budget import configure,verify,CONTRACT,MAX_PIXELS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='/storage/zjs/res/selection_v2/visibility/examples/manifest.json')
    parser.add_argument('--aligned-only',action='store_true')
    parser.add_argument('--max-items',type=int,default=0)
    args=parser.parse_args();root=Path(args.manifest).parent
    examples=json.loads(Path(args.manifest).read_text())['examples']
    if args.aligned_only:
        supported=[]
        for example in examples:
            status=Path(example['output'])/'render_status.json'
            if status.exists() and json.loads(status.read_text()).get('alignment_verified'):
                supported.append(example)
        # Round-robin BOTH source and task. Taking the first IDs per source
        # would fill all Janus slots with web_generate and omit edits/demos.
        grouped={}
        for example in sorted(supported,key=lambda e:e['id']):
            grouped.setdefault((example['dataset'],example.get('source_task',example['task'])),[]).append(example)
        grouped={k:grouped[k] for k in sorted(grouped)}
        examples=[]
        while any(grouped.values()):
            for group in grouped.values():
                if group:examples.append(group.pop(0))
    if args.max_items:examples=examples[:args.max_items]
    if not examples:raise ValueError('No eligible diagnostics to extract')
    model_path='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,
          device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True).eval()
    processor=configure(AutoProcessor.from_pretrained(model_path,local_files_only=True))
    counts=dict(reused=0,extracted=0,failed=0)
    for example in examples:
        directory=Path(example['output'])
        dest=directory/'focus_status.json'
        if dest.exists() and json.loads(dest.read_text()).get('pixel_budget_contract')==CONTRACT:
            counts['reused']+=1
            continue
        spec=json.loads((directory/'sample.json').read_text())
        with open(spec['input'],'rb') as imagefile:image_bytes=imagefile.read()
        start=time.time()
        try:
            if 'prefill_messages' in spec:
                conversation,images,_=canonical_prefill(dict(messages=spec['prefill_messages']+
                    [dict(role='assistant',content=spec['code'])],images=[dict(bytes=image_bytes)]),'janus')
            elif spec.get('dataset','vinci')=='vinci':
                conversation,images,_=canonical_prefill(dict(user_content=spec['prompt'],
                    assistant_content=spec['code'],image=image_bytes),'vinci')
            else:raise ValueError('Exact message roles/image positions not yet restored')
            text=processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=images,return_tensors='pt')
            actual_grids=verify(inputs)
            inputs=inputs.to('cuda')
            if inputs['input_ids'].shape[-1]>8192:
                raise ValueError('Pilot context exceeds registered 8192 limit')
            ids=inputs['input_ids'][0].cpu().numpy()
            mm=inputs.get('mm_token_type_ids')
            maps=image_mapping(ids,inputs['image_grid_thw'].cpu().numpy(),model.config.image_token_id,
                  model.config.vision_config.spatial_merge_size,None if mm is None else mm[0].cpu().numpy())
            query=int(torch.nonzero(inputs['attention_mask'][0])[-1])
            positions=np.concatenate([m['positions'] for m in maps]).tolist()
            assert query>max(positions)
            collector=QueryAttention([query],positions).attach(model)
            try:
                with torch.inference_mode():model(**inputs,use_cache=False,logits_to_keep=1)
            finally:collector.close()
            attention=np.stack([collector.rows[i][0].numpy() for i in range(36)])
            assert attention.shape==(36,len(positions))
            np.savez_compressed(directory/'attention.npz',attention=attention,
                                positions=positions,grid=maps[0]['grid'])
            report=dict(state='attention_extracted',query_position=query,
                        query_decoded=processor.tokenizer.decode([int(ids[query])]),
                        sequence_length=len(ids),grid=maps[0]['grid'],max_pixels=MAX_PIXELS,
                        pixel_budget_contract=CONTRACT,image_grid_thw=actual_grids,
                        model=model_path,elapsed_seconds=time.time()-start)
            render_status=directory/'render_status.json'
            if render_status.exists():
                render=json.loads(render_status.read_text())
                if render.get('alignment_verified'):
                    relevance=np.asarray(Image.open(directory/'relevance.png'),dtype=float)/255
                    target=target_area(relevance)
                    if target is not None:
                        vg=project_area(np.ones_like(relevance),maps[0]['grid'])
                        tg=project_area(target,maps[0]['grid'])
                        values=layer_focus(attention,vg,tg)
                        if values is not None:
                            report.update(state='scored',layers=values.tolist(),focus_all=float(values.mean()),
                                          focus_mid=float(values[12:25].mean()))
                        else:report['support']='invalid_attention_mass'
                    else:report['support']='uninformative_relevance'
                else:report['support']=render['focus_support']
            else:report['support']='pending_cpu_render'
            atomic_json(dest,report)
            counts['extracted']+=1
            print(spec['id'],json.dumps(report),flush=True)
        except Exception as exc:
            counts['failed']+=1
            atomic_json(dest,dict(state='extraction_failed',error=type(exc).__name__+':'+str(exc)[:500]))
            print(spec['id'],type(exc).__name__,str(exc),flush=True)
    report=('example_extraction.json' if root.name=='examples' else
            'real_audit_extraction.json' if root.name=='real_audit_200_v2' else
            root.name+'_extraction.json')
    atomic_json('/storage/zjs/res/selection_v2/reports/'+report,dict(state='finished',total=len(examples),
                ids=[s['id'] for s in examples],manifest=args.manifest,counts=counts,pixel_budget_contract=CONTRACT))


if __name__=='__main__':main()
