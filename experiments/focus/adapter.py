"""Canonical prefill without answer leakage; explicit image placeholder contract."""
import base64
import io
import re
from PIL import Image,ImageOps

PLACEHOLDER_CONTRACT='native-image-prefix-literals-v2'


def image_placeholder_spans(messages,image_count):
    """Bind declared images, preserving literal SVG tags in native text.

    Normal exact-count rows retain their original positions. If extra tags
    occur, only unambiguous leading, standalone user-message markers may bind
    images; any other standalone marker makes the row unsupported. With no
    declared images all tags are literal text. No text or answers are rewritten.
    """
    spans=[[m.span() for m in re.finditer('<image>',msg['content'])] for msg in messages]
    total=sum(map(len,spans))
    if image_count==0:return [[] for _ in messages]
    if total==image_count:return spans
    if total<image_count:raise ValueError('Unassigned images: input/target role is ambiguous')
    bound=[]
    for msg,occurrences in zip(messages,spans):
        text=msg['content'];selected=[]
        prefix=re.match(r'(?:[ \t]*<image>[ \t]*\r?\n)+',text) if msg['role']=='user' else None
        for a,b in occurrences:
            if prefix and b<=prefix.end():selected.append((a,b));continue
            line_start=text.rfind('\n',0,a)+1
            line_end=text.find('\n',b)
            if line_end<0:line_end=len(text)
            if not text[line_start:a].strip() and not text[b:line_end].strip():
                raise ValueError('Ambiguous standalone image marker outside declared image prefix')
        bound.append(selected)
    if sum(map(len,bound))!=image_count:
        raise ValueError('Image placeholders cannot be bound unambiguously')
    return bound


def decode_image(raw):
    if isinstance(raw, dict):
        if raw.get('bytes') is None:
            raise ValueError('External image paths need a verified source resolver')
        raw=raw['bytes']
    if isinstance(raw,str):
        raw=base64.b64decode(raw.split(',')[-1],validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def canonical_prefill(record,dataset):
    if dataset=='vinci':
        messages=[{'role':'user','content':record['user_content']},
                  {'role':'assistant','content':record['assistant_content']}]
        raw_images=[record['image']] if record.get('image') else []
    else:
        messages=record['messages']
        raw_images=record.get('images') or []
    if not messages or messages[-1]['role']!='assistant':
        raise ValueError('Expected a final supervised assistant turn')
    answer=messages[-1]['content']
    image_index=0;conversation=[];images=[]
    prefill=messages[:-1]
    if any(not isinstance(m['content'],str) for m in prefill):
        raise ValueError('Unexpected message content schema')
    bindings=image_placeholder_spans(prefill,len(raw_images))
    for message,spans in zip(prefill,bindings):
        if not isinstance(message['content'],str):
            raise ValueError('Unexpected message content schema')
        content=[]
        offset=0
        for start,end in spans:
            if start>offset:content.append({'type':'text','text':message['content'][offset:start]})
            image=decode_image(raw_images[image_index]);image_index+=1;images.append(image)
            content.append({'type':'image','image':image});offset=end
        if offset<len(message['content']):
            content.append({'type':'text','text':message['content'][offset:]})
        conversation.append({'role':message['role'],'content':content})
    if image_index!=len(raw_images):
        raise ValueError('Unassigned images: input/target role is ambiguous')
    if not answer or not conversation:
        raise ValueError('Missing answer or prompt')
    return conversation,images,answer


def user_instruction_positions(tokenizer,ids,image_token_id):
    """Select actual user message content, excluding role/image special tokens."""
    import numpy as np
    ids=np.asarray(ids)
    start=tokenizer.convert_tokens_to_ids('<|im_start|>')
    end=tokenizer.convert_tokens_to_ids('<|im_end|>')
    user_prefix=tokenizer.encode('<|im_start|>user\n',add_special_tokens=False)
    selected=[];special=set(tokenizer.all_special_ids)|{image_token_id}
    for pos in np.flatnonzero(ids==start):
        if ids[pos:pos+len(user_prefix)].tolist()!=user_prefix:continue
        stop=np.flatnonzero(ids[pos+len(user_prefix):]==end)
        if not len(stop):raise ValueError('Unterminated user message')
        lo=pos+len(user_prefix);hi=lo+int(stop[0])
        selected.extend(i for i in range(lo,hi) if int(ids[i]) not in special)
    return selected
