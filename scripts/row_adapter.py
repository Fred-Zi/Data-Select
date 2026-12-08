"""Convert a public JanusCode or VinciCoder row to an ms-swift SFT record."""

import hashlib
import io
import re
from pathlib import Path

from PIL import Image


def _check_image_positions(messages, image_count):
    if not image_count:
        return  # Literal SVG <image> in code is ordinary text.

    # Swift binds the first N image markers in message order. Keep the original
    # text (including literal code tags) only when those positions are the inputs.
    slots = [(i, match.start()) for i, msg in enumerate(messages)
             for match in re.finditer('<image>', msg['content'])]
    inputs = [(i, start) for i, start in slots if messages[i]['role'] in ('user', 'system')]
    if len(inputs) != image_count:
        # Some web-edit instructions contain literal <image> in the source
        # code after a prefix of standalone markers for the supplied screenshots.
        inputs = []
        for i, msg in enumerate(messages):
            if msg['role'] != 'user':
                continue
            prefix = re.match(r'(?:[ \t]*<image>[ \t]*(?:\r?\n|$))+', msg['content'])
            if prefix:
                inputs.extend((i, m.start()) for m in re.finditer('<image>', prefix.group()))
    if len(inputs) != image_count or slots[:image_count] != inputs:
        raise ValueError(f'cannot bind {image_count} source images to input markers in order')


def _save_image(image, image_dir):
    # Janus stores HF Image structs; Vinci stores a binary column.
    raw = image.get('bytes') if isinstance(image, dict) else image
    if not isinstance(raw, (bytes, bytearray, memoryview)) or not raw:
        raise ValueError('missing embedded image bytes')
    with Image.open(io.BytesIO(raw)) as im:
        fmt = im.format.lower()
    extension = 'jpg' if fmt == 'jpeg' else fmt
    digest = hashlib.sha256(raw).hexdigest()
    path = image_dir / digest[:2] / f'{digest}.{extension}'
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return str(path)


def to_swift(row, dataset, image_dir, record_key):
    """Return messages and absolute image paths underneath the given staging directory."""
    try:
        if dataset == 'vinci':
            messages = [{'role': 'user', 'content': row['user_content']},
                        {'role': 'assistant', 'content': row['assistant_content']}]
            images = [row['image']] if row['image'] is not None else []
        elif dataset == 'janus':
            messages = row['messages']
            images = row['images'] or []
        else:
            raise ValueError(f'unknown dataset {dataset!r}')
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError('expected a conversation containing a prompt and an answer')
        for msg in messages:
            if msg['role'] not in ('system', 'user', 'assistant') or not isinstance(msg['content'], str):
                raise ValueError('unexpected native message role or content')
        if (messages[-1]['role'] != 'assistant' or not messages[-1]['content'].strip()
                or not any(msg['role'] == 'user' for msg in messages[:-1])):
            raise ValueError('missing user prompt or final assistant answer')
        if not isinstance(images, list):
            raise ValueError('unexpected images column')
        _check_image_positions(messages, len(images))
        image_dir = Path(image_dir).absolute()
        return {'messages': messages, 'images': [_save_image(image, image_dir) for image in images]}
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f'invalid {dataset} row {record_key}: {exc}') from exc
