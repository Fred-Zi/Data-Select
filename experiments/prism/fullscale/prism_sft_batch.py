"""Bounded multimodal microbatches for the existing token-weighted SFT update."""
import torch


MAX_MICROBATCH = 8
PADDED_TOKEN_LIMIT = 8192
NO_RECOMPUTE_LIMIT = 4096


def group_end(token_counts, start, cap=MAX_MICROBATCH):
    end = start + 1
    peak = int(token_counts[start])
    while end < min(len(token_counts), start + cap):
        candidate = max(peak, int(token_counts[end]))
        if candidate * (end - start + 1) > PADDED_TOKEN_LIMIT:
            break
        peak = candidate
        end += 1
    return end


def collate(batches, pad_token):
    if len(batches) == 1:
        return batches[0]
    width = max(b['input_ids'].shape[1] for b in batches)
    result = {}
    for key, fill in [('input_ids', pad_token), ('attention_mask', 0), ('labels', -100)]:
        result[key] = torch.cat([
            torch.nn.functional.pad(b[key], (0, width-b[key].shape[1]), value=fill)
            for b in batches
        ])
    for key in ('pixel_values', 'image_grid_thw'):
        parts = [b[key] for b in batches if key in b]
        if parts:
            result[key] = torch.cat(parts)
    assert set(result) == set().union(*(set(b) for b in batches))
    return result


def token_losses(model, batch, supervised, chunk=256):
    """Return per-record CE sums from one multimodal forward pass."""
    from torch.utils.checkpoint import checkpoint

    core = model.get_base_model()
    targets = batch['labels'][:, 1:]
    inputs = {key: value for key, value in batch.items() if key != 'labels'}
    hidden = core.model(**inputs, use_cache=False).last_hidden_state[:, :-1]
    valid = targets != -100
    h, y = hidden[valid], targets[valid]
    assert len(y) == sum(supervised)

    def ce(x, yy):
        return torch.nn.functional.cross_entropy(core.lm_head(x).float(), yy, reduction='none')

    blocks = [checkpoint(ce, h[i:i+chunk], y[i:i+chunk], use_reentrant=False)
              for i in range(0, len(y), chunk)]
    return torch.stack([loss.sum() for loss in torch.cat(blocks).split(supervised)])


def backward(model, batches, metas, denominator, pad_token, legacy_loss, *, force_recompute=False, force_offload=False):
    """Compute the gradient for one group and return detached per-sample CE."""
    from contextlib import nullcontext

    lengths = [m['tokens'] for m in metas]
    supervised = [m['supervised_tokens'] for m in metas]
    padded_tokens = max(lengths) * len(lengths)
    offload = force_offload or max(lengths) > 8192
    if padded_tokens <= NO_RECOMPUTE_LIMIT and not force_recompute:
        model.gradient_checkpointing_disable()
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    batch = {k: v.cuda() for k, v in collate(batches, pad_token).items()}
    with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
        if len(batches) == 1:
            loss = legacy_loss(model, batch)
            (loss * supervised[0] / denominator).backward()
            mean = [float(loss.detach())]
        else:
            loss = token_losses(model, batch, supervised)
            (loss.sum() / denominator).backward()
            mean = [v / n for v, n in zip(loss.detach().tolist(), supervised)]
    return mean, offload
