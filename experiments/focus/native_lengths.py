"""Exact native chat token lengths using previously decoded image dimensions.

This never reads image payloads. Its token/grid equivalence to actual Swift
encoding must pass on the 200 diagnostics before full-pool use.
"""
import numpy as np
from adapter import image_placeholder_spans,user_instruction_positions
from image_budget import MIN_PIXELS,MAX_PIXELS
from qwen_vl_utils.vision_process import smart_resize

LENGTH_CONTRACT='native-template-single-resize-dimensions-v1'
IMAGE_TAG='<|vision_start|><|image_pad|><|vision_end|>'


def lengths_text(processor,messages,image_sizes):
    spans=image_placeholder_spans(messages[:-1],len(image_sizes))
    transformed=[]
    for message,bindings in zip(messages[:-1],spans):
        text=message['content'];parts=[];offset=0
        if any(token in text for token in ['<|image_pad|>','<|vision_start|>','<|vision_end|>']):
            raise ValueError('Reserved vision tokens in native text require explicit audit')
        for a,b in bindings:
            parts.extend([text[offset:a],IMAGE_TAG]);offset=b
        parts.append(text[offset:]);transformed.append(dict(role=message['role'],content=''.join(parts)))
    if any(token in messages[-1]['content'] for token in ['<|image_pad|>','<|vision_start|>','<|vision_end|>']):
        raise ValueError('Reserved vision tokens in native answer require explicit audit')
    prefix=processor.apply_chat_template(transformed,tokenize=False,add_generation_prompt=True)
    full=processor.apply_chat_template(transformed+[messages[-1]],tokenize=False,add_generation_prompt=False)
    grids=[]
    for width,height in image_sizes:
        h,w=smart_resize(int(height),int(width),factor=32,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)
        grids.append([1,h//16,w//16])
    expansion=sum(h*w//4-1 for t,h,w in grids)
    return prefix,full,grids,expansion


def token_lengths(processor,prepared):
    texts=[s for row in prepared for s in row[:2]]
    encoded=processor.tokenizer(texts,add_special_tokens=False,return_attention_mask=False,
                               return_token_type_ids=False)['input_ids']
    result=[]
    for i,row in enumerate(prepared):
        pre,full=encoded[2*i:2*i+2];grids,expansion=row[2:]
        if pre!=full[:len(pre)]:raise ValueError('Native assistant prefix changed at token boundary')
        image_id=processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        positions=np.flatnonzero(np.asarray(pre)==image_id)
        queries=user_instruction_positions(processor.tokenizer,pre,image_id) if len(positions) else []
        causal=any(q>int(positions[0]) for q in queries) if len(positions) else False
        result.append(dict(prefill_tokens=len(pre)+expansion,full_tokens=len(full)+expansion,
                           image_grid_thw=grids,scal_causal_order_possible=causal))
    return result
