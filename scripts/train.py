#!/usr/bin/env python3
"""One continuous VinciCoder epoch with three nested selection budgets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import timedelta

from prepare_subset import LABELS, read_manifest, sha256
from schedule import Schedule


def metadata(labels=LABELS):
    m = json.loads(labels.with_name('metadata.json').read_bytes())
    read_manifest(labels)
    return m


def indexed_data(root, meta):
    receipt = json.loads((root / 'prepared.json').read_bytes())
    entry = meta['files'][LABELS.name]
    if receipt['labels_sha256'] != entry['sha256'] or receipt['count'] != entry['count']:
        raise ValueError('Wrong prepared data for this branch, or incomplete selection')
    path = root / 'train.jsonl'
    digest = hashlib.sha256()
    offsets = []
    with path.open('rb') as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            offsets.append(offset)
            digest.update(line)
    if digest.hexdigest() != receipt['train_sha256'] or len(offsets) != entry['count']:
        raise ValueError('Corrupted or reordered training file')
    return offsets, receipt['train_sha256']


def open_model(path, device):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.image_processor.size = {'shortest_edge': 65536, 'longest_edge': 1048576}
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
        attn_implementation='sdpa').to(device)
    base.config.use_cache = False
    targets = (r'model\.language_model\.layers\.\d+\.'
               r'(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets,
                                            task_type='CAUSAL_LM', bias='none'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) != base.config.text_config.num_hidden_layers * 14:
        raise ValueError('Unexpected trainable layer count')
    return proc, model, base, trainable


def encode(proc, root, row):
    from PIL import Image
    import torch
    user, assistant = row['messages']
    before, after = user['content'].split('<image>')
    parts = ([dict(type='text', text=before)] if before else []) + [dict(type='image')]
    if after:
        parts.append(dict(type='text', text=after))
    msgs = [dict(role='user', content=parts),
            dict(role='assistant', content=[dict(type='text', text=assistant['content'])])]
    prefix = proc.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if text != prefix + assistant['content'] + '<|im_end|>\n':
        raise ValueError('Unexpected Qwen template for ' + row['record_key'])
    a, b = proc.tokenizer([prefix, text], add_special_tokens=False, verbose=False).input_ids
    n = len(b) - len(a) - 1
    path = root / row['images'][0]
    with Image.open(path) as im:
        x = proc(text=text, images=[im.convert('RGB')], return_tensors='pt')
    ids = x.input_ids[0]
    if (n < 1 or b[:len(a)] != a or len(ids) > 32768 or
            ids[-2].item() != proc.tokenizer.convert_tokens_to_ids('<|im_end|>') or
            not torch.equal(ids[-n-1:-1], torch.tensor(b[len(a):-1]))):
        raise ValueError('Invalid answer span or context >32768 for ' + row['record_key'])
    return x, len(ids)-n-1, n


def loss_sum(entries, proc, base, device):
    import torch
    from torch.utils.checkpoint import checkpoint
    from torch.nn.utils.rnn import pad_sequence
    tensors = {}
    for k in entries[0][0]:
        values = [e[0][k] for e in entries]
        if k in ('pixel_values', 'image_grid_thw'):
            v = torch.cat(values)
        elif k in ('input_ids', 'attention_mask', 'mm_token_type_ids', 'token_type_ids'):
            pad = proc.tokenizer.pad_token_id if k == 'input_ids' else 0
            v = pad_sequence([q[0] for q in values], batch_first=True, padding_value=pad)
        else:
            raise ValueError(f'Unsupported processor output {k}')
        tensors[k] = v.to(device)
    hidden = base.model(**tensors, use_cache=False, return_dict=True).last_hidden_state

    def ce(h, labels):
        return torch.nn.functional.cross_entropy(base.lm_head(h).float(), labels, reduction='sum')

    losses = []
    for j, (_, start, n) in enumerate(entries):
        hs = hidden[j, start-1:start-1+n]
        ts = tensors['input_ids'][j, start:start+n]
        for h, t in zip(hs.split(128), ts.split(128)):
            losses.append(checkpoint(ce, h, t, use_reentrant=False))
    return torch.stack(losses).sum()


def microbatches(entries, batch_size, budget):
    batch, longest = [], 0
    for e in entries:
        length = e[0]['input_ids'].numel()
        if batch and (len(batch) == batch_size or (budget and max(length, longest)*(len(batch)+1) > budget)):
            yield batch
            batch, longest = [], 0
        batch.append(e)
        longest = max(longest, length)
    if batch:
        yield batch


def sync_gradients(params, stats, world):
    """Sum once per optimizer step. Even ranks with zero rows join the collectives."""
    import torch
    import torch.distributed as dist
    if world > 1:
        dist.all_reduce(stats)
    if stats[1].item() < 1 or not torch.isfinite(stats).all():
        raise ValueError('Empty step or non-finite loss')
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    if world > 1:
        dist.all_reduce(flat)
    flat.mul_(1024 / stats[1].item())
    for p, grad in zip(params, flat.split([p.numel() for p in params])):
        p.grad.copy_(grad.view_as(p))
    return torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)


def snapshot(out, name, step, model, optimizer, signature, rank, world, device):
    import torch
    import torch.distributed as dist
    state = [torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None]
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    if rank == 0:
        with tempfile.TemporaryDirectory(dir=out, prefix='.saving-') as tmp:
            folder = Path(tmp) / name
            model.save_pretrained(folder, safe_serialization=True)
            torch.save(dict(optimizer=optimizer.state_dict(), rng=states), folder / 'resume.pt')
            (folder / 'progress.json').write_text(json.dumps(dict(global_step=step, run=signature), indent=2))
            folder.rename(out / name)
        if name.startswith('step-'):
            for old in sorted(out.glob('step-[0-9]*'))[:-2]:
                if (old / 'progress.json').is_file():
                    shutil.rmtree(old)
        print(f'Saved {out/name} at step {step}', flush=True)
    if world > 1:
        dist.barrier()


def restore(out, signature, model, optimizer, rank, device):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    choices = []
    for p in out.glob('*/progress.json'):
        if p.parent.name.startswith(('step-', 'checkpoint-')):
            saved = json.loads(p.read_bytes())
            if saved['run'] != signature:
                raise ValueError(f'Incompatible checkpoint {p.parent}')
            choices.append((saved['global_step'], p.parent))
    if not choices:
        return 0
    step, path = max(choices)
    weights = load_file(path / 'adapter_model.safetensors')
    result = set_peft_model_state_dict(model, weights)
    if result.unexpected_keys or any('lora_' in s for s in result.missing_keys):
        raise ValueError(f'Incompatible LoRA checkpoint {path}')
    state = torch.load(path / 'resume.pt', weights_only=True, map_location='cpu')
    optimizer.load_state_dict(state['optimizer'])
    cpu, gpu = state['rng'][rank]
    torch.set_rng_state(cpu)
    if gpu is not None:
        torch.cuda.set_rng_state(gpu, device)
    return step


def training_loop(args, meta, plan, rank, world, device):
    import torch
    import torch.distributed as dist
    from tqdm import tqdm
    out = args.output_dir
    offsets, data_sha = indexed_data(args.data_dir, meta)
    spec = dict(method=meta['method'], labels=meta['files'][LABELS.name]['sha256'], data=data_sha,
                model=str(args.model_dir.resolve()), world=world, seed=args.seed, batch=args.batch_size,
                accumulation=args.grad_accum, budget=args.dynamic_batch, lr=args.lr,
                milestones=plan.milestones(), ends=plan.ends)
    spec = json.loads(json.dumps(spec))
    if rank == 0:
        if out.exists() and any(out.iterdir()):
            if not args.resume or json.loads((out/'run.json').read_bytes()) != spec:
                raise ValueError('Choose a fresh output directory or use --resume with the same configuration')
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out/'run.json').write_text(json.dumps(spec, indent=2))
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed)
    proc, model, base, params = open_model(args.model_dir, device)
    if world > 1:
        with torch.no_grad():
            for param in params:
                dist.broadcast(param, 0)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01, fused=device.type == 'cuda')
    torch.manual_seed(args.seed + rank)
    start = restore(out, spec, model, optimizer, rank, device) if args.resume else 0
    if rank == 0 and args.resume and (out/'logging.jsonl').exists():
        tmp = out/'logging.tmp'
        with tmp.open('w') as dest, (out/'logging.jsonl').open() as src:
            for i, line in enumerate(src):
                if i >= start:
                    break
                if json.loads(line)['step'] != i+1:
                    raise ValueError('Inconsistent training log')
                dest.write(line)
        tmp.replace(out/'logging.jsonl')
    limits = plan.milestones()
    if start >= (args.stop_after // 10) * plan.steps:
        if rank == 0:
            print(f'Requested milestone already reached at step {start}')
        return
    progress = tqdm(total=plan.total, initial=start, unit='step', disable=rank != 0)
    with (args.data_dir/'train.jsonl').open('rb') as stream:
        def rows(indices):
            for index in indices:
                stream.seek(offsets[index])
                yield encode(proc, args.data_dir, json.loads(stream.readline()))

        for s in range(start, plan.total):
            step = s + 1
            lr = plan.lr(s, args.lr)
            optimizer.param_groups[0]['lr'] = lr
            indices = plan.batch(s)
            optimizer.zero_grad(set_to_none=True)
            stats = torch.zeros(3, dtype=torch.float64, device=device)
            # No DDP implicit resampling. Weight every supervised token equally across ranks.
            batches = microbatches(rows(indices[rank::world]), args.batch_size, args.dynamic_batch)
            for group in batches:
                loss = loss_sum(group, proc, base, device)
                (loss / 1024).backward()
                stats[0] += loss.detach()
                stats[1] += sum(x[2] for x in group)
                stats[2] += len(group)
            norm = sync_gradients(params, stats, world)
            if int(stats[2]) != len(indices):
                raise ValueError('Global sample coverage mismatch')
            optimizer.step()
            if rank == 0:
                report = dict(step=step, max_steps=plan.total, stage=(s//plan.steps+1)*10,
                              loss=float(stats[0]/stats[1]), grad_norm=float(norm), lr=lr,
                              samples=len(indices), tokens=int(stats[1]))
                with (out/'logging.jsonl').open('a') as f:
                    print(json.dumps(report, allow_nan=False), file=f)
                progress.set_postfix(loss=round(report['loss'], 4), stage=f"{report['stage']}%", refresh=False)
                progress.update(1)
            if step in limits or step % args.save_steps == 0:
                name = f'checkpoint-{limits[step]}pct' if step in limits else f'step-{step:08d}'
                snapshot(out, name, step, model, optimizer, spec, rank, world, device)
            if step in limits and limits[step] == args.stop_after:
                break
    progress.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', type=Path, default=LABELS, help='Path to the generated vinci.tsv.gz')
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--num-gpus', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1, help='Max samples per GPU per microbatch')
    p.add_argument('--grad-accum', type=int, help='Default targets global batch 16')
    p.add_argument('--dynamic-batch', type=int, default=8192, help='Padded token budget per GPU, 0 disables splitting')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-steps', type=int, default=500)
    p.add_argument('--stop-after', type=int, choices=(10, 20, 30), default=30)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--plan', action='store_true', help='Check the selection and show boundaries without loading the model')
    p.add_argument('--cpu', action='store_true', help='Small test models only')
    args = p.parse_args()
    if min(args.batch_size, args.num_gpus, args.save_steps) < 1 or args.seed < 0 or args.dynamic_batch < 0:
        p.error('Invalid batch, device count, save interval, seed or token budget')
    if args.grad_accum is None:
        args.grad_accum = max(1, 16 // (args.num_gpus * args.batch_size))
    if args.grad_accum < 1 or not 0 < args.lr < 1:
        p.error('Invalid gradient accumulation or learning rate')
    meta = metadata(args.labels)
    plan = Schedule(tuple(meta['cumulative']), args.num_gpus*args.batch_size*args.grad_accum, args.seed)
    if 'RANK' not in os.environ:
        print(json.dumps(dict(method=meta['method'], cumulative=plan.ends, global_batch=plan.global_batch,
                              steps_per_stage=plan.steps, step_to_percent=plan.milestones())), flush=True)
    if args.plan:
        return
    if not args.data_dir or not args.model_dir or not args.output_dir:
        p.error('Training needs --data-dir, --model-dir and --output-dir')
    if 'RANK' not in os.environ and args.num_gpus > 1:
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc_per_node', str(args.num_gpus), str(Path(__file__).resolve()), *sys.argv[1:]], check=True)
        return
    import torch
    import torch.distributed as dist
    rank = int(os.getenv('RANK', '0'))
    world = int(os.getenv('WORLD_SIZE', '1'))
    if world != args.num_gpus:
        p.error('Expected one process per requested device')
    device = torch.device('cpu' if args.cpu else f'cuda:{rank}')
    if not args.cpu:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('gloo' if args.cpu else 'nccl', timeout=timedelta(minutes=30))
    try:
        training_loop(args, meta, plan, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
