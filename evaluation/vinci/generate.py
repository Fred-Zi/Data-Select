"""Standalone, single-GPU Qwen3-VL/PEFT inference for the six Vinci evaluation splits."""
import fcntl
import hashlib
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

CONTEXT = 16384
CAPS = {'chart600': 4096, 'chart1800': 4096, 'web': 4096, 'svg': 8192, 'plot': 2000, 'chem': 2048}
TEXT_FIRST = {'chart600', 'chart1800', 'web', 'plot'}
MIN_PIXELS = 65536
MAX_PIXELS = 16777216


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _base_files(base):
    index = base/'model.safetensors.index.json'
    if index.is_file():
        weights = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        if not weights or any(Path(f).name != f for f in weights):
            raise ValueError(f'Invalid Qwen weight index: {index}')
        yield index
        for name in weights:
            yield base/name
    else:
        yield base/'model.safetensors'
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                 'tokenizer.json', 'chat_template.json', 'chat_template.jinja', 'added_tokens.json',
                 'special_tokens_map.json', 'merges.txt', 'vocab.json', 'processor_config.json',
                 'video_preprocessor_config.json'):
        if (base/name).is_file():
            yield base/name


def _policy(split, sample_id):
    if split == 'svg':
        return 42 + int(sample_id), dict(do_sample=True, temperature=.7, top_p=.9, top_k=20, num_beams=3)
    if split.startswith('chart'):
        return 42, dict(do_sample=True, temperature=.1, top_p=1., top_k=0, num_beams=1)
    return (2024 if split == 'web' else 42), dict(do_sample=False, num_beams=1)


def protocol_signature():
    return {
        'source_sha256': _sha(Path(__file__)),
        'backend': 'transformers+peft, BF16, SDPA, one example per generation call',
        'context_tokens': CONTEXT, 'max_new_tokens': CAPS,
        'image_min_pixels': MIN_PIXELS, 'image_max_pixels': MAX_PIXELS,
        'text_then_image': sorted(TEXT_FIRST), 'svg_seed_rule': '42 + numeric sample ID',
        'example_decoding': {s: _policy(s, '0') for s in CAPS},
        'versions': {m: version(m) for m in ('torch', 'transformers', 'peft', 'pillow', 'torchvision')},
    }


def _rows(path, inputs, limit):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'Missing input records in {path}')
    ids = set()
    prepared = []
    for row in rows:
        key = str(row['id'])
        if key in ('', '.', '..') or Path(key).name != key or key in ids:
            raise ValueError(f'Duplicate or invalid example ID {key!r} in {path}')
        ids.add(key)
        if limit is not None and len(prepared) == limit:
            continue
        relative = Path(row['image'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'{path}, {key}: expected an image path relative to the inputs directory')
        img = inputs / relative
        if not isinstance(row['prompt'], str) or not row['prompt'] or not img.is_file():
            raise ValueError(f'{path}, {key}: missing prompt or image {img}')
        prepared.append((key, row['prompt'], img))
    return prepared


def _load(base, adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError('Generation requires one visible CUDA GPU; run on your allocated GPU node.')
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.image_processor.size = {'shortest_edge': MIN_PIXELS, 'longest_edge': MAX_PIXELS}
    processor.tokenizer.padding_side = 'left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda:0'}, local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False).eval()
    return processor, model


def _predict(model, processor, split, key, prompt, image):
    import torch
    from PIL import Image
    from transformers import set_seed

    with Image.open(image) as opened:
        rgb = opened.convert('RGB')
    try:
        content = [dict(type='image', image=rgb), dict(type='text', text=prompt)]
        if split in TEXT_FIRST:
            content.reverse()
        batch = processor.apply_chat_template(
            [dict(role='user', content=content)], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors='pt').to(model.device)
    finally:
        rgb.close()
    n = int(batch.input_ids.shape[1])
    cap = min(CAPS[split], CONTEXT-n)
    if cap < 1:
        raise ValueError(f'{split}/{key}: prompt uses {n} of {CONTEXT} context tokens')
    seed, options = _policy(split, key)
    set_seed(seed)
    with torch.inference_mode():
        generated = model.generate(**batch, **options, max_new_tokens=cap, use_cache=True,
                                   return_dict_in_generate=False, output_scores=False)
    tokens = generated[0, n:].tolist()
    eos = model.generation_config.eos_token_id
    endings = {eos} if isinstance(eos, int) else set(eos or [])
    stop = next((i for i, token in enumerate(tokens) if token in endings), None)
    if stop is not None:
        tokens = tokens[:stop+1]
    return {
        'text': processor.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        'prompt_tokens': n, 'output_tokens': len(tokens), 'effective_max_new_tokens': cap,
        'finish_reason': 'stop' if stop is not None else 'length',
        'image_grid_thw': batch.image_grid_thw.tolist(), 'seed': seed, 'decoding': options,
    }


def generate(base: Path, adapter: Path, inputs: Path, out: Path, splits: list[str], limit: int | None):
    """Generate resumable out/predictions/<split>/<id>.prediction.json from inputs/<split>.json.

    UniSVG uses three-beam sampling with a per-ID seed. The historical run used seeded
    groups with mixed SDPA/FlashAttention kernels. Other historical tasks used vLLM.
    """
    base, adapter, inputs, out = (Path(p).resolve() for p in (base, adapter, inputs, out))
    if not splits or len(set(splits)) != len(splits) or set(splits)-CAPS.keys():
        raise ValueError(f'Specify distinct splits chosen from {list(CAPS)}')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    manifests = {s: inputs/f'{s}.json' for s in splits}
    records = {s: _rows(manifests[s], inputs, limit) for s in splits}
    print('Verifying base and adapter weights for reproducible resume.', flush=True)
    identity = {
        'base_sha256': {p.name: _sha(p) for p in _base_files(base)},
        'adapter_sha256': {name: _sha(adapter/name) for name in ('adapter_config.json', 'adapter_model.safetensors')},
        'protocol': protocol_signature(),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.model.lock').open('a') as global_lock:
        fcntl.flock(global_lock, fcntl.LOCK_EX)
        identity_file = out/'model.json'
        if identity_file.exists():
            if json.loads(identity_file.read_bytes()) != json.loads(json.dumps(identity)):
                raise ValueError(f'{out}: another model or protocol used this directory. Choose a new output directory.')
        else:
            _atomic_json(identity_file, identity)
    processor = model = None
    for split in splits:
        target = out/'predictions'/split
        target.mkdir(parents=True, exist_ok=True)
        run = dict(**identity, split=split, input_manifest_sha256=_sha(manifests[split]))
        signature = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
        with (target/'.generation.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Another process is generating {split} in {out}') from exc
            meta = target/'.generation.json'
            if meta.is_file():
                if json.loads(meta.read_bytes()) != json.loads(json.dumps(run)):
                    raise ValueError(f'{target}: model, input manifest, library versions or protocol changed. Use a new output directory.')
            elif any(target.glob('*.prediction.json')):
                raise ValueError(f'{target}: existing predictions have no generation metadata. Use a new output directory.')
            else:
                _atomic_json(meta, run)
            total = len(records[split])
            written = 0
            for pos, (key, prompt, image) in enumerate(records[split], start=1):
                dest = target/f'{key}.prediction.json'
                image_sha = _sha(image)
                if dest.exists():
                    old = json.loads(dest.read_bytes())
                    if not (old.get('id') == key and old.get('run_signature') == signature
                            and old.get('image_sha256') == image_sha and isinstance(old.get('text'), str)
                            and isinstance(old.get('output_tokens'), int)):
                        raise ValueError(f'{dest}: saved prediction or source image does not match this run')
                    continue
                if model is None:
                    processor, model = _load(base, adapter)
                result = _predict(model, processor, split, key, prompt, image)
                _atomic_json(dest, dict(id=key, split=split, run_signature=signature, image_sha256=image_sha, **result))
                written += 1
                if written == 1 or written % 10 == 0:
                    print(f'{split}: {pos}/{total}', flush=True)
            print(f'{split}: {total}/{total} predictions ready ({written} newly generated)', flush=True)
