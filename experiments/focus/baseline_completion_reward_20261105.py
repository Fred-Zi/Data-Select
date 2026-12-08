"""Run the already-downloaded official DeBERTa reward independently of CLIP."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')


def main():
    torch.set_num_threads(4);started=time.time()
    info=json.loads((OUT/'reward_download.json').read_text())
    model=AutoModelForSequenceClassification.from_pretrained(info['path'],local_files_only=True).cuda().eval()
    tokenizer=AutoTokenizer.from_pretrained(info['path'],local_files_only=True)
    samples=[s for d in json.loads((OUT/'instruction_manifest.json').read_text())['datasets'].values() for s in d['train']]
    rows=[]
    for i,sample in enumerate(samples):
        question='\n'.join(m['content'] for m in sample['messages'][:-1] if m['role']=='user')
        answer=sample['messages'][-1]['content']
        inputs=tokenizer(question,answer,return_tensors='pt',truncation=False).to('cuda')
        assert inputs.input_ids.shape[1]<=8192,'No silent truncation'
        with torch.inference_mode():value=float(model(**inputs).logits[0,0])
        assert np.isfinite(value)
        rows.append(dict(id=sample['id'],reward_score=round(value,4),reward_tokens=inputs.input_ids.shape[1],reward_truncated=False))
        if i%20==0 or i==len(samples)-1:
            print(json.dumps(dict(done=i+1,total=len(samples))),flush=True)
            atomic_json(OUT/'reward_metrics.json',dict(state='running',results=rows))
    atomic_json(OUT/'reward_metrics.json',dict(state='completed',results=rows,model=info,
        seconds=time.time()-started,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        adaptation='native user code instruction replaces original caption prompt; same official DeBERTa weights and untruncated pair tokenization'))


if __name__=='__main__':main()
