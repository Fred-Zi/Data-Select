"""Repeat the user's local-logit VFL, all 36 decoder boundaries.

Primary flip_rate deliberately retains historical unshifted code positions.
Aligned next-token and attribute diagnostics are reported separately. No free
generation, layer shortlist, or predetermined L18 enters peak identification.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from runtime import atomic_json, disk_reserve_gib

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101')
CODE = Path(__file__).resolve().parent
MODEL = '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
sys.path.insert(0, '/storage/zjs/code/eval_infer')
from vfl_swap import PROMPT_CHART, PROMPT_WEB, resize_max, code_span, attribute_positions


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def budget():
    if shutil.disk_usage(ROOT).free < disk_reserve_gib() * 1024**3:
        raise RuntimeError('VFL disk reserve: require at least20GiB')


class VFL:
    def __init__(self):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map={'': 'cuda'},
            attn_implementation='eager', local_files_only=True).eval()
        self.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.lm = self.model.model.language_model
        self.device = next(self.model.parameters()).device
        assert len(self.lm.layers) == 36

    def inputs(self, image, task, code, force_size=None):
        prompt = PROMPT_CHART if task == 'chart' else PROMPT_WEB
        conv = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
        text = self.proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        with Image.open(image) as opened:
            img = resize_max(opened.convert('RGB'), 448)
        # Historical webpages can change screenshot height. The original VFL
        # resized the source to the resized target's size before processing.
        if force_size is not None and img.size != force_size:
            img = img.resize(force_size)
        x = self.proc(images=[img], text=text + code, return_tensors='pt').to(self.device)
        cs, ce = code_span(self.proc, x)
        assert 1 <= cs < ce == x['input_ids'].shape[1]
        assert ce <= 32768
        pos = (x['mm_token_type_ids'][0] != 0).nonzero(as_tuple=True)[0]
        assert len(pos) > 0 and bool(torch.all(pos < cs))
        return x, cs, ce, pos

    def forward(self, x, cs, ce, pos, capture_all=False, boundary=None, donor=None,
                remaining_deepstack=False):
        states, hidden, bundle, handles = {}, {}, {}, []
        calls = {'patch': 0}

        def source_lm(module, args, kwargs):
            bundle['deepstack'] = [v.detach().clone() for v in kwargs.get('deepstack_visual_embeds', [])]

        def input_hook(i):
            def hook(module, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                states[i] = h[:, pos].detach().clone()
            return hook

        def output_hook(i):
            def hook(module, args, out):
                h = out[0] if isinstance(out, tuple) else out
                hidden[i] = h[:, cs-1:ce].detach().clone()
            return hook

        if capture_all:
            handles.append(self.lm.register_forward_pre_hook(source_lm, with_kwargs=True))
            handles.extend(l.register_forward_pre_hook(input_hook(i), with_kwargs=True)
                           for i, l in enumerate(self.lm.layers))
        for i in (range(36) if capture_all else sorted({boundary, 35})):
            handles.append(self.lm.layers[i].register_forward_hook(output_hook(i)))
        if donor is not None:
            assert boundary is not None

            def patch(module, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                h = h.clone()
                h[:, pos] = donor['states'][boundary].to(h)
                calls['patch'] += 1
                return ((h,) + args[1:], kwargs) if args else (args, dict(kwargs, hidden_states=h))

            handles.append(self.lm.layers[boundary].register_forward_pre_hook(patch, with_kwargs=True))
            if remaining_deepstack and boundary < 3:
                def patch_ds(module, args, kwargs):
                    ds = list(kwargs.get('deepstack_visual_embeds', []))
                    for i in range(boundary, len(ds)):
                        ds[i] = donor['bundle']['deepstack'][i]
                    return args, dict(kwargs, deepstack_visual_embeds=ds)
                handles.append(self.lm.register_forward_pre_hook(patch_ds, with_kwargs=True))
        try:
            with torch.inference_mode():
                self.model(**x, use_cache=False, logits_to_keep=1)
        finally:
            for handle in handles:
                handle.remove()
        if donor is not None:
            assert calls['patch'] == 1, calls
        return dict(states=states, hidden=hidden, bundle=bundle)

    def readout(self, hidden, baseline_arg=None):
        predictions, maxima, old_logits = [], [], []
        with torch.inference_mode():
            for start in range(0, hidden.shape[1], 256):
                lg = self.model.lm_head(self.lm.norm(hidden[:, start:start+256])).float()[0]
                val, arg = lg.max(dim=-1)
                predictions.append(arg.cpu().numpy())
                maxima.append(val.cpu().numpy())
                if baseline_arg is not None:
                    index = torch.as_tensor(baseline_arg[start:start+len(arg)], device=lg.device)
                    old_logits.append(lg.gather(1, index[:, None])[:, 0].cpu().numpy())
        result = dict(arg=np.concatenate(predictions), maximum=np.concatenate(maxima))
        if old_logits:
            result['old_logits'] = np.concatenate(old_logits)
        return result

    def attr_offsets(self, pair, side, x, cs, ce):
        if pair.get('historical'):
            kind = pair['historical_kind']
            other = pair['historical_target_code']
            source_x = self.inputs(pair['b']['image'], pair['task'], other)[0] if kind == 'chart' else None
            positions, target = attribute_positions(self.proc, kind, pair['a']['teacher_code'], other,
                                                     x, source_x, cs, ce)
            return [p-cs for p in (positions or []) if cs <= p < ce], sorted(target or [])
        code = Path(pair[side]['code']).read_text()
        tokenized = self.proc.tokenizer(code, add_special_tokens=False, return_offsets_mapping=True)
        actual = x['input_ids'][0, cs:ce].tolist()
        assert actual == tokenized['input_ids'], 'Teacher code token boundaries differ; do not guess attribute offsets'
        lo, hi = pair[side]['attribute_span']
        selected = [i for i, (a, b) in enumerate(tokenized['offset_mapping']) if a < hi and b > lo]
        assert selected
        donor_side = 'b' if side == 'a' else 'a'
        donor_code = Path(pair[donor_side]['code']).read_text()
        dl, dh = pair[donor_side]['attribute_span']
        target = self.proc.tokenizer(donor_code[dl:dh], add_special_tokens=False)['input_ids']
        return selected, sorted(set(target))

    def scan(self, pair, recipient):
        donor_side = 'b' if recipient == 'a' else 'a'
        code = pair['a']['teacher_code'] if pair.get('historical') else Path(pair[recipient]['code']).read_text()
        x, cs, ce, pos = self.inputs(pair[recipient]['image'], pair['task'], code)
        with Image.open(pair[recipient]['image']) as opened:
            target_size = resize_max(opened.convert('RGB'), 448).size
        y, ds, de, dp = self.inputs(pair[donor_side]['image'], pair['task'], code, force_size=target_size)
        assert torch.equal(x['input_ids'], y['input_ids'])
        assert torch.equal(x['image_grid_thw'], y['image_grid_thw'])
        assert (cs, ce) == (ds, de) and torch.equal(pos, dp)
        attribute, target_tokens = self.attr_offsets(pair, recipient, x, cs, ce)
        source = self.forward(y, cs, ce, pos, capture_all=True)
        del source['hidden']
        base = self.forward(x, cs, ce, pos, capture_all=True)
        baseline = {i: self.readout(h) for i, h in base['hidden'].items()}
        del base
        curves = {k: [] for k in ('flip_rate', 'aligned_flip_rate', 'attr_flip', 'aligned_attr_flip',
            'e2e_flip', 'aligned_e2e_flip', 'aligned_e2e_attr_flip', 'logit_delta', 'hit_attr')}
        aligned_attr = np.asarray(attribute, dtype=int)
        for layer in range(36):
            budget()
            patched = self.forward(x, cs, ce, pos, boundary=layer, donor=source)
            local = self.readout(patched['hidden'][layer], baseline[layer]['arg'])
            final = local if layer == 35 else self.readout(patched['hidden'][35])
            old = local['arg'][1:] != baseline[layer]['arg'][1:]
            aligned = local['arg'][:-1] != baseline[layer]['arg'][:-1]
            final_old = final['arg'][1:] != baseline[35]['arg'][1:]
            final_aligned = final['arg'][:-1] != baseline[35]['arg'][:-1]
            curves['flip_rate'].append(float(old.mean()))
            curves['aligned_flip_rate'].append(float(aligned.mean()))
            curves['attr_flip'].append(float(old[aligned_attr].mean()) if attribute else None)
            curves['aligned_attr_flip'].append(float(aligned[aligned_attr].mean()) if attribute else None)
            curves['e2e_flip'].append(float(final_old.mean()))
            curves['aligned_e2e_flip'].append(float(final_aligned.mean()))
            curves['aligned_e2e_attr_flip'].append(float(final_aligned[aligned_attr].mean()) if attribute else None)
            curves['logit_delta'].append(float((baseline[layer]['maximum'][1:]-local['old_logits'][1:]).mean()))
            curves['hit_attr'].append(float(np.isin(local['arg'][:-1][aligned_attr], target_tokens).mean()) if attribute else None)
            del patched, local, final
        del source
        return dict(pair=pair['id'], recipient=recipient, donor=donor_side, task=pair['task'],
            attribute=pair['attribute'], template_family=pair['template_family'], n_vis=len(pos),
            code_len=ce-cs, n_attr=len(attribute), grid=x['image_grid_thw'].tolist(), curves=curves,
            primary='historical local flip_rate at cs:ce; no causal-shift reinterpretation',
            aligned='predictions at cs-1:ce-1 for teacher code cs:ce; separate sensitivity diagnostic',
            hit_attr='fixed denominator over all attribute positions; target-token membership diagnostic only',
            early_policy='historical boundary-only swap; recipient later deepstack retained;0..2 interpreted separately')


def controls(vfl):
    pair = json.loads((ROOT/'historical_manifest.json').read_text())['pairs'][-1]
    code = pair['a']['teacher_code']
    x, cs, ce, pos = vfl.inputs(pair['a']['image'], pair['task'], code)
    base = vfl.forward(x, cs, ce, pos, capture_all=True)
    baseline = {i: vfl.readout(h) for i, h in base['hidden'].items()}
    errors = []
    for layer in range(36):
        patched = vfl.forward(x, cs, ce, pos, boundary=layer, donor=base)
        local = vfl.readout(patched['hidden'][layer])
        final = vfl.readout(patched['hidden'][35])
        error = float((patched['hidden'][layer]-base['hidden'][layer]).abs().max())
        assert error == 0 and np.array_equal(local['arg'], baseline[layer]['arg'])
        assert np.array_equal(final['arg'], baseline[35]['arg'])
        errors.append(dict(layer=layer, self_swap_max_hidden_error=error))
    # Independently check shifted indexing against the model's full output.
    with torch.inference_mode():
        full = vfl.model(**x, use_cache=False).logits[0]
        direct = full[cs-1:ce-1].argmax(-1).cpu().numpy()
    assert np.array_equal(direct, baseline[35]['arg'][:-1])
    atomic_json(ROOT/'controls.json', dict(state='passed', self_swap=errors,
        final_readout_matches_direct_shifted_logits=True, primary_historical_indexing_retained=True,
        gpu_script_sha256=sha(__file__), model=MODEL, timestamp=time.time()))
    print('36-layer self-swap and direct shifted-logit controls passed', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['controls', 'scan'], required=True)
    ap.add_argument('--split', choices=['historical', 'dev', 'test'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    args = ap.parse_args()
    assert 0 <= args.shard < args.shards
    budget()
    protocol = json.loads((ROOT/'protocol.json').read_text())
    assert protocol['scripts']['vfl_repeat_gpu.py'] == sha(__file__)
    vfl = VFL()
    if args.mode == 'controls':
        controls(vfl)
        return
    assert json.loads((ROOT/'controls.json').read_text())['state'] == 'passed'
    if args.split == 'test':
        frozen = json.loads((ROOT/'dev_frozen_peaks.json').read_text())
        assert frozen['state'] == 'frozen' and frozen['protocol_sha256'] == sha(ROOT/'protocol.json')
    manifest = ROOT/(args.split+'_manifest.json')
    assert sha(manifest) == protocol['manifests'][args.split]
    data = json.loads(manifest.read_text())
    provenance = dict(protocol_sha256=sha(ROOT/'protocol.json'), manifest_sha256=sha(manifest),
                      runner_sha256=sha(__file__))
    folder = ROOT/args.split/'rows'
    for pair in data['pairs'][args.shard::args.shards]:
        for recipient in (['a'] if args.split == 'historical' else ['a', 'b']):
            output = folder/(pair['id']+'_'+recipient+'.json')
            if output.exists():
                assert json.loads(output.read_text())['provenance'] == provenance
                continue
            budget()
            start = time.time()
            row = vfl.scan(pair, recipient)
            row.update(provenance=provenance, split=args.split, seconds=time.time()-start)
            atomic_json(output, row)
            print(json.dumps(dict(split=args.split, pair=pair['id'], recipient=recipient,
                seconds=row['seconds'], peak=int(np.argmax(np.convolve(row['curves']['flip_rate'], np.ones(3)/3, mode='same'))))), flush=True)


if __name__ == '__main__':
    main()
