"""Directional attribute likelihood under the original boundary-only VFL swap.

Two full attribute candidates are scored, never an unordered target token set.
Readouts are causally shifted. Intermediate readouts remain a logit-lens probe,
not an assertion of executable or freely generated attribute correctness.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from runtime import atomic_json, disk_reserve_gib
from vfl_repeat_gpu import VFL

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_fine_20261103')
HERE = Path(__file__).resolve().parent


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class FineVFL(VFL):
    def score(self, h, targets, start):
        positions = torch.arange(start, len(targets), device=h.device)
        expected = torch.tensor(targets[start:], device=h.device)
        with torch.inference_mode():
            logits = self.model.lm_head(self.lm.norm(h[:, positions])).float()[0]
            logp = logits.log_softmax(-1).gather(1, expected[:, None])[:, 0]
            correct = logits.argmax(-1) == expected
        return dict(sum_logprob=float(logp.sum()), mean_logprob=float(logp.mean()),
                    token_accuracy=float(correct.float().mean()),
                    teacher_forced_all_tokens_correct=float(correct.all()),
                    token_logprobs=logp.cpu().tolist(), token_correct=correct.cpu().tolist())

    def scan_direction(self, pair, recipient):
        donor = 'b' if recipient == 'a' else 'a'
        branches = {}
        for candidate in ['a', 'b']:
            full = Path(pair[candidate]['code']).read_text()
            lo, hi = pair[candidate]['attribute_span']
            code = full[:hi]  # No unrelated suffix or future teacher answer.
            x, cs, ce, pos = self.inputs(pair[recipient]['image'], pair['task'], code)
            y, ds, de, dp = self.inputs(pair[donor]['image'], pair['task'], code)
            assert torch.equal(x['input_ids'], y['input_ids'])
            assert torch.equal(x['image_grid_thw'], y['image_grid_thw'])
            assert torch.equal(pos, dp) and (cs, ce) == (ds, de)
            branches[candidate] = dict(x=x, y=y, cs=cs, ce=ce, pos=pos,
                                      ids=x['input_ids'][0, cs:ce].tolist())
        a, b = [branches[s]['ids'] for s in ['a', 'b']]
        common = 0
        while common < min(len(a), len(b)) and a[common] == b[common]:
            common += 1
        assert 0 <= common < min(len(a), len(b)), 'Candidates require different nonempty token continuations'
        common_char = Path(pair['a']['code']).read_text()[:pair['a']['attribute_span'][0]]
        assert common_char == Path(pair['b']['code']).read_text()[:pair['b']['attribute_span'][0]]
        scores = {}
        audit = []
        for candidate, branch in branches.items():
            x, y, cs, ce, pos = [branch[k] for k in ['x', 'y', 'cs', 'ce', 'pos']]
            source = self.forward(y, cs, ce, pos, capture_all=True)
            base = self.forward(x, cs, ce, pos, capture_all=True)
            score = lambda h: self.score(h, branch['ids'], common)
            baseline = [score(base['hidden'][l]) for l in range(36)]
            clean_donor = [score(source['hidden'][l]) for l in range(36)]
            del base
            del source['hidden']
            local, final = [], []
            for layer in range(36):
                if shutil.disk_usage(ROOT).free < disk_reserve_gib()*1024**3:
                    raise RuntimeError('Fine VFL central20GiB disk gate')
                patched = self.forward(x, cs, ce, pos, boundary=layer, donor=source)
                local.append(score(patched['hidden'][layer]))
                final.append(local[-1] if layer == 35 else score(patched['hidden'][35]))
                del patched
            scores[candidate] = dict(baseline=baseline, clean_donor=clean_donor, local=local, final=final)
            audit.append(dict(candidate=candidate, code_length=ce-cs, common_tokens=common,
                              scored_ids=branch['ids'][common:], scored_text=self.proc.tokenizer.decode(branch['ids'][common:])))
            del source
        curves = {k: [] for k in ['local_directional_gain', 'final_directional_gain',
            'local_target_logodds', 'final_target_logodds', 'local_clean_visual_logodds_gain',
            'final_clean_visual_logodds_gain', 'local_donor_token_accuracy_gain',
            'final_donor_token_accuracy_gain', 'local_donor_sequence_accuracy',
            'final_donor_sequence_accuracy', 'local_mean_logprob_directional_gain']}
        def odds(stage, layer, field='sum_logprob'):
            return scores[donor][stage][layer][field]-scores[recipient][stage][layer][field]
        for layer in range(36):
            for tag, stage, base_layer in [('local', 'local', layer), ('final', 'final', 35)]:
                base = odds('baseline', base_layer)
                patched = odds(stage, layer)
                curves[f'{tag}_target_logodds'].append(patched)
                curves[f'{tag}_directional_gain'].append(patched-base)
                curves[f'{tag}_clean_visual_logodds_gain'].append(odds('clean_donor', base_layer)-base)
                curves[f'{tag}_donor_token_accuracy_gain'].append(
                    scores[donor][stage][layer]['token_accuracy']-scores[donor]['baseline'][base_layer]['token_accuracy'])
                curves[f'{tag}_donor_sequence_accuracy'].append(scores[donor][stage][layer]['teacher_forced_all_tokens_correct'])
            curves['local_mean_logprob_directional_gain'].append(
                odds('local', layer, 'mean_logprob')-odds('baseline', layer, 'mean_logprob'))
        return dict(pair=pair['id'], task=pair['task'], attribute=pair['attribute'],
                    template_family=pair['template_family'], recipient=recipient, donor=donor,
                    curves=curves, candidate_audit=audit, candidate_scores=scores,
                    scope='attribute candidate likelihood diagnostic; not free generation accuracy',
                    early_policy='original boundary-only, recipient DeepStack retained; exclude0..2 from peak selection',
                    provenance=dict(protocol_sha256=sha(ROOT/'protocol.json'), runner_sha256=sha(__file__),
                                    manifest_sha256=sha(ROOT/(pair['split']+'_manifest.json'))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=2)
    args = ap.parse_args()
    protocol = read(ROOT/'protocol.json')
    for filename, digest in protocol['scripts'].items():
        assert sha(HERE/filename) == digest, 'Frozen fine VFL code changed'
    if args.split == 'test':
        assert read(ROOT/'dev_frozen.json')['protocol_sha256'] == sha(ROOT/'protocol.json')
    vfl = FineVFL()
    # Preserve the all36 original self-swap and shifted final-head controls.
    # They were run against this unchanged imported implementation on Nov1.
    inherited = read('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101/controls.json')
    assert inherited['state'] == 'passed'
    assert inherited['gpu_script_sha256'] == sha(HERE/'vfl_repeat_gpu.py')
    pairs = read(ROOT/(args.split+'_manifest.json'))['pairs']
    folder = ROOT/args.split/'rows'; folder.mkdir(parents=True, exist_ok=True)
    first = True
    for pair in pairs[args.shard::args.shards]:
        for side in ['a', 'b']:
            out = folder/f"{pair['id']}_{side}.json"
            if out.exists():
                assert read(out)['provenance']['protocol_sha256'] == sha(ROOT/'protocol.json')
                continue
            started = time.time()
            if first:
                # Independent full-output gather verifies custom attr logprob indexing.
                code = Path(pair[side]['code']).read_text()[:pair[side]['attribute_span'][1]]
                x, cs, ce, pos = vfl.inputs(pair[side]['image'], pair['task'], code)
                base = vfl.forward(x, cs, ce, pos, capture_all=True)
                ids = x['input_ids'][0, cs:ce].tolist()
                custom = vfl.score(base['hidden'][35], ids, 0)['sum_logprob']
                with torch.inference_mode():
                    logits = vfl.model(**x, use_cache=False).logits[0, cs-1:ce-1].float()
                    direct = logits.log_softmax(-1).gather(1, x['input_ids'][0, cs:ce, None]).sum().item()
                assert abs(custom-direct) < .01, (custom, direct)
                swap = vfl.forward(x, cs, ce, pos, boundary=25, donor=base)
                assert torch.equal(swap['hidden'][25], base['hidden'][25])
                atomic_json(ROOT/'controls'/f'{args.split}_{args.shard}.json', dict(state='passed',
                    custom_logprob=custom, direct_logprob=direct, self_swap_L25_exact=True,
                    inherited_all36_controls=str(Path('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101/controls.json'))))
                del x, base, swap, logits
                first = False
            row = vfl.scan_direction(pair, side)
            row['seconds'] = time.time()-started
            atomic_json(out, row)
            print(args.split, pair['id'], side, f"{row['seconds']:.1f}s", flush=True)


if __name__ == '__main__': main()
