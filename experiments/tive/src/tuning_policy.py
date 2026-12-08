"""Choose a recomputation profile from measured timings and matched numerical controls."""
import hashlib
import json
import sys
from pathlib import Path

def choose(profile):
    rows=profile['trials']
    # Above this length both paths execute the original graph and offload policy.
    affected=[r for r in rows if r['tokens']<=8192]
    gain=sum(r['base_s'] for r in affected)/sum(r['fast_s'] for r in affected) if affected else 1.
    loss_rng=all(r['loss_equal'] and r['rng_equal'] for r in rows)
    deterministic=all(r['deterministic_equal'] for r in rows)
    # In normal mode the original BF16 attention backward is nondeterministic.
    # Require per-example differences to track a repeated unmodified backward.
    in_repeat_range=all(r['grads_equal'] or r['relative_gradient_error']<=1.25*r['original_repeat_error'] for r in rows)
    return dict(active=bool(gain>=1.02 and loss_rng and deterministic and in_repeat_range),
                changed_path_speed_ratio=gain,changed_length_trials=len(affected),
                all_losses_rng_equal=loss_rng,all_deterministic_equal=deterministic,
                all_within_native_repeat_envelope=in_repeat_range,
                repeat_envelope_multiplier=1.25,minimum_changed_path_gain=1.02)

def main(stage):
    log=Path('logs/gpu_tuning')
    profile_file=log/(stage+'.json')
    profile=json.loads(profile_file.read_bytes())
    if 'decision' in profile:return
    raw=log/(stage+'.measured.json')
    encoded=profile_file.read_bytes()
    if not raw.exists():raw.write_bytes(encoded)
    assert raw.read_bytes()==encoded
    decision=choose(profile)
    profile.update(active=decision['active'],decision=decision,
                   measurements_sha256=hashlib.sha256(encoded).hexdigest(),
                   decision_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    tmp=profile_file.with_suffix('.decision.tmp')
    tmp.write_text(json.dumps(profile,allow_nan=False))
    tmp.replace(profile_file)
    print('GPU tuning decision',stage,decision,flush=True)

if __name__=='__main__':main(sys.argv[1])
