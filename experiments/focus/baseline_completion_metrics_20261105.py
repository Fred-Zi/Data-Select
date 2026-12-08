"""IG4 original local CLIP/reward/length metrics on actual native code samples."""
import gc
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from runtime import atomic_json

OUT = Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
sys.path.insert(0,str(OUT/'vendor'))
import open_clip


def main():
    torch.set_num_threads(4)
    started=time.time()
    samples=[s for d in json.loads((OUT/'instruction_manifest.json').read_text())['datasets'].values() for s in d['train']]
    info=json.loads((OUT/'clip_download.json').read_text())
    path=Path(info['path'])
    # Sequential read avoids hundreds of cold mmap faults during tensor loading.
    with (path/'open_clip_model.safetensors').open('rb',buffering=0) as source:
        os.posix_fadvise(source.fileno(),0,0,os.POSIX_FADV_SEQUENTIAL)
        while source.read(16*2**20):
            pass
    # Same model/config as official ViT-bigG-14 / laion2b_s39b_b160k.
    clip,_,preprocess=open_clip.create_model_and_transforms('ViT-bigG-14',
        pretrained=str(path/'open_clip_model.safetensors'),device='cuda',precision='fp32')
    clip.eval()
    tokenizer=open_clip.get_tokenizer('ViT-bigG-14')
    features={}
    rows=[]
    with torch.inference_mode():
        for i,sample in enumerate(samples):
            answer=sample['messages'][-1]['content']
            with Image.open(sample['images'][0]) as image:
                pixels=preprocess(image.convert('RGB')).unsqueeze(0).cuda()
            vi=clip.encode_image(pixels)
            sentences=answer.split('.')[:10]
            ids=tokenizer(sentences).cuda()
            te=clip.encode_text(ids)
            v=vi/vi.norm(dim=-1,keepdim=True)
            t=te/te.norm(dim=-1,keepdim=True)
            score=float((100*v@t.mean(0,keepdim=True).T).sum())
            assert np.isfinite(score)
            features[sample['id']]=vi[0].float().cpu()
            # Preserve official character denominator and double scaling used by train.py.
            rows.append(dict(id=sample['id'],dataset=sample['dataset'],task=sample['task'],
                clip_score=round(score,4),length_score=10*len(answer)/1009,
                answer_characters=len(answer),clip_sentence_count=len(sentences)))
            if i%20==0 or i==len(samples)-1:
                print(json.dumps(dict(stage='clip',done=i+1,total=len(samples))),flush=True)
                atomic_json(OUT/'metrics_progress.json',dict(stage='clip',done=i+1,total=len(samples)))
    torch.save(features,OUT/'clip_bigG_features.pt')
    atomic_json(OUT/'clip_metrics.json',rows)
    del clip,pixels,vi,te,v,t,ids
    gc.collect();torch.cuda.empty_cache()
    reward_result=json.loads((OUT/'reward_metrics.json').read_text())
    assert reward_result['state']=='completed'
    reward=reward_result['model']
    by_id={r['id']:r for r in reward_result['results']}
    assert set(by_id)=={s['id'] for s in samples}
    for row in rows:row.update(by_id[row['id']])
    atomic_json(OUT/'metrics.json',dict(state='completed',results=rows,seconds=time.time()-started,
        peak_gpu_gib=max(torch.cuda.max_memory_allocated()/2**30,reward_result['peak_gpu_gib']),
        separate_reward_seconds=reward_result['seconds'],
        models=dict(clip=info,reward=reward),
        contract='Official ViT-bigG-14 FP32 score: normalize each text sentence, average first10 dot-separated sentences, multiply100; OpenAssistant DeBERTa scalar; length10*chars/1009',
        adaptations=['Native code instruction used as reward question instead of caption prompt',
                     'CLIP retains original first10 sentences and 77-token limits; target-model training inputs untruncated'],
        external_api_calls=0))


if __name__=='__main__':
    main()
