"""Batched selection for the bias-free attention/MLP LoRA adapters used by TIVE and ICONS."""
from contextlib import contextmanager
from functools import partial


def collate(entries, pad_id, device):
    """Right pad text, keeping each answer span and all visual patches in sample order."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    rows = [entry[0] for entry in entries]
    result = {}
    for key in rows[0]:
        if key in ('input_ids', 'attention_mask', 'mm_token_type_ids', 'token_type_ids'):
            result[key] = pad_sequence([row[key][0] for row in rows], batch_first=True,
                                       padding_value=pad_id if key == 'input_ids' else 0)
        elif key in ('pixel_values', 'image_grid_thw'):
            result[key] = torch.cat([row[key] for row in rows], dim=0)
        else:
            raise ValueError(f'Unsupported batched input {key}; use --batch-size 1')
    if 'attention_mask' not in result:
        result['attention_mask'] = pad_sequence([torch.ones_like(row['input_ids'][0]) for row in rows],
                                                batch_first=True, padding_value=0)
    return {k: v.to(device) for k, v in result.items()}


def _linear(weight, x):
    import torch
    return torch.bmm(x, weight.transpose(1, 2))


@contextmanager
def independent_weights(model, params, count):
    """Give each example its own gradient leaf while sharing the frozen LoRA values.

    A regular Linear.backward would sum gradients over examples. A strided batch
    of detached weight views and bmm preserve that dimension, including during
    activation checkpoint recomputation. Only the adapter linears are replaced.
    """
    import torch

    layers = {id(layer.weight): layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)}
    leaves = []
    replaced = []
    try:
        for param in params:
            layer = layers.get(id(param))
            if layer is None or layer.bias is not None or 'forward' in vars(layer):
                raise ValueError('Expected unmodified bias-free LoRA linear layers; use --batch-size 1')
            leaf = param.detach().expand(count, -1, -1).requires_grad_()
            leaves.append(leaf)
            layer.forward = partial(_linear, leaf)
            replaced.append(layer)
        yield leaves
    finally:
        for layer in replaced:
            del layer.forward


def batch_gradients(entries, base, model, params, ptrs, pad_id, offload):
    """Return one [batch, out, in] gradient per parameter, in the original projection order."""
    import torch
    from torch.nn.functional import cross_entropy
    from torch.utils.checkpoint import checkpoint

    inputs = collate(entries, pad_id, params[0].device)
    model.zero_grad(set_to_none=True)

    def ce(hidden, targets):
        return cross_entropy(base.lm_head(hidden).float(), targets, reduction='sum')

    with independent_weights(model, params, len(entries)) as leaves, offload((inputs, None, None), ptrs):
        hidden = base.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        losses = []
        for i, (_, start, length) in enumerate(entries):
            h = hidden[i, start-1:start-1+length]
            targets = inputs['input_ids'][i, start:start+length]
            chunks = [checkpoint(ce, x, y, use_reentrant=False)
                      for x, y in zip(h.split(128), targets.split(128))]
            losses.append(torch.stack(chunks).sum() / length)
        # Each loss depends on exactly one slice of each leaf, never average across examples.
        return torch.autograd.grad(torch.stack(losses).sum(), leaves)


def pending_rows(ids, batch_size, single, batch):
    """Preserve journal order across a partial block, final short batch, or OOM retry."""
    offset = 0
    while offset < len(ids):
        chunk = ids[offset:offset + batch_size]
        if len(chunk) == 1:
            results = [single(int(chunk[0]))]
        else:
            import torch
            try:
                results = batch([int(i) for i in chunk])
            except torch.cuda.OutOfMemoryError:
                results = None
            if results is None:
                # Free the exception traceback (and its tensors) before emptying the cache.
                torch.cuda.empty_cache()
                batch_size = max(1, len(chunk) // 2)
                print(f'CUDA OOM; retrying uncommitted rows with batch size {batch_size} for this block', flush=True)
                continue
        yield from zip(chunk, results, strict=True)
        offset += len(chunk)
