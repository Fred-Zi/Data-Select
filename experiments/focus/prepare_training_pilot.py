"""Synthetic context-length calibration; no corpus/dev/test samples are trained."""
import json
import argparse
from pathlib import Path
from PIL import Image,ImageDraw
from transformers import AutoProcessor
from runtime import atomic_json
from image_budget import configure,verify


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-length',type=int,choices=[8192,16384,32768],default=8192)
    parser.add_argument('--output',type=Path,default=Path('/storage/zjs/data/selection_v2_synthetic_pilot'))
    args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=True)
    if (out/'train.jsonl').exists():raise ValueError('Existing synthetic pilot preserved; choose a new output')
    processor=configure(AutoProcessor.from_pretrained('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True))
    image=Image.new('RGB',(1024,1024),'white');draw=ImageDraw.Draw(image)
    draw.rectangle((128,128,640,768),fill='blue');image.save(out/'input.png')
    prompt='Generate SVG markup to reproduce this image.'
    template=processor.apply_chat_template([{'role':'user','content':[{'type':'image','image':image},
                  {'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True)
    prefix=processor(text=[template],images=[image],return_tensors='pt');verify(prefix)
    prefix_len=prefix['input_ids'].shape[-1]
    rows=[];lengths=[]
    unit='<rect x="128" y="128" width="512" height="640" fill="blue"/>\n'
    targets={8192:(2048,4096,6144,8000),16384:(4096,8192,12000,16000),32768:(8192,16384,24576,32000)}[args.max_length]
    for target in targets:
        low,high=1,max(400,target//10)
        while low<high:
            mid=(low+high+1)//2
            answer='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">\n'+unit*mid+'</svg>'
            length=prefix_len+len(processor.tokenizer.encode(answer,add_special_tokens=False))+2
            if length<=target:low=mid
            else:high=mid-1
        answer='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">\n'+unit*low+'</svg>'
        length=prefix_len+len(processor.tokenizer.encode(answer,add_special_tokens=False))+2
        assert length<=args.max_length
        row=dict(messages=[{'role':'user','content':'<image>\n'+prompt},{'role':'assistant','content':answer}],
                 images=[str(out/'input.png')])
        rows.extend([row]*4)
        lengths.append(dict(target=target,estimated_length=length,rectangles=low))
    with (out/'train.jsonl').open('w') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    atomic_json(out/'provenance.json',dict(purpose='synthetic_memory_and_optimizer_smoke_test_only',
                 corpus_samples_used=0,rows=len(rows),prefill_length=prefix_len,lengths=lengths,max_length=args.max_length))
    print(lengths,flush=True)


if __name__=='__main__':main()
