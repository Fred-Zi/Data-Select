"""Batched Qwen3-VL inference with the Vinci per-task decoding settings."""

from contextlib import ExitStack
import hashlib
import json

if __package__:
    from .generate import CAPS, CONTEXT, TEXT_FIRST, _policy, _predict
else:
    from generate import CAPS, CONTEXT, TEXT_FIRST, _policy, _predict


def _encode(processor, split, rows):
    from PIL import Image

    conversations = []
    with ExitStack() as stack:
        for _, prompt, path in rows:
            with Image.open(path) as opened:
                rgb = opened.convert('RGB')
            stack.callback(rgb.close)
            content = [dict(type='image', image=rgb), dict(type='text', text=prompt)]
            if split in TEXT_FIRST:
                content.reverse()
            conversations.append([dict(role='user', content=content)])
        return processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=True, return_tensors='pt',
            return_dict=True, processor_kwargs={'padding': True},
        )


def predict_batch(model, processor, split, rows):
    """Decode [(id, prompt, image_path), ...] and return results in the same order."""
    import torch
    from transformers import set_seed

    if not rows:
        return []
    if len(rows) == 1:
        key, prompt, image = rows[0]
        return [dict(_predict(model, processor, split, key, prompt, image), batch_ids=[key])]

    batch = _encode(processor, split, rows)
    lengths = batch.attention_mask.sum(dim=1).tolist()
    groups = {}
    for pos, length in enumerate(lengths):
        cap = min(CAPS[split], CONTEXT - length)
        if cap < 1:
            raise ValueError(f'{split}/{rows[pos][0]}: prompt uses {length} of {CONTEXT} context tokens')
        groups.setdefault(cap, []).append(pos)
    if len(groups) > 1:
        # HF takes one max_new_tokens per call. Re-pad the rare context-limited
        # subgroups so a longer neighbour never shortens another row's answer.
        del batch
        results = [None] * len(rows)
        for positions in groups.values():
            group = [rows[pos] for pos in positions]
            for pos, result in zip(positions, predict_batch(model, processor, split, group), strict=True):
                results[pos] = result
        return results

    cap = next(iter(groups))
    ids = [row[0] for row in rows]
    seed, options = _policy(split, ids[0])
    if options['do_sample']:
        # Transformers samples the whole batch from one RNG stream, including
        # its three-beam sampling path. Record the actual seed and membership.
        identity = json.dumps([split, ids], ensure_ascii=False, separators=(',', ':')).encode()
        seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], 'big')
    set_seed(seed)
    grids = batch.image_grid_thw.tolist()
    padded_width = batch.input_ids.shape[1]
    batch = batch.to(model.device)
    with torch.inference_mode():
        sequences = model.generate(
            **batch, **options, max_new_tokens=cap, num_return_sequences=1, use_cache=True,
            return_dict_in_generate=False, output_scores=False,
        )
    eos = model.generation_config.eos_token_id
    endings = {eos} if isinstance(eos, int) else set(eos or [])
    results = []
    for tokens, length, grid in zip(sequences[:, padded_width:].tolist(), lengths, grids, strict=True):
        stop = next((i for i, token in enumerate(tokens) if token in endings), None)
        if stop is not None:
            tokens = tokens[:stop + 1]
        results.append(dict(
            text=processor.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            prompt_tokens=length, output_tokens=len(tokens), effective_max_new_tokens=cap,
            finish_reason='stop' if stop is not None else 'length', image_grid_thw=[grid],
            seed=seed, decoding=options, batch_ids=ids,
        ))
    return results
