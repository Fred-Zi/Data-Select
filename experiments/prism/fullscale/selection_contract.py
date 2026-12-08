"""Select an exact global budget using the baseline's own preference order."""
import json

import numpy as np

import prism_data as data


POLICY = data.ROOT/'configs/fullscale/selection.json'
CONFIG = json.loads(POLICY.read_text())
PRISM_VARIANT = 'PRISM-v5-Top10-FullPool'
PRISM_SELECTED = data.ROOT/'selected_ids/fullscale/prism_top10'
PRISM_SCORES = data.ROOT/'scores/fullscale/prism_top10'


def train_root(source, pilot=False):
    return data.ROOT/'artifacts/fullscale/prism'/('sft-pilot' if pilot else f'sft-top10/{source}')


def top_indices(source, method, records):
    """Return indices into the full source score table in preference order."""
    frozen = data.REPORT['sources'][source]
    n = frozen['eligible_train_N']
    numerator, denominator = CONFIG['budget_fraction']
    k = (2*n*numerator + denominator)//(2*denominator)
    assert len(records) == n and frozen['selected_budget_K'] == k

    eligible = np.flatnonzero(records['score_available'] & np.isfinite(records['score']))
    if len(eligible) < k:
        raise ValueError(f'{source} {method}: {len(eligible)} valid scores for {k} training places')
    scores = records['score'][eligible]
    if CONFIG['baseline_order'][method] == 'descending':
        scores = -scores
    return eligible[np.lexsort((records['key'][eligible].view('S32'), scores))[:k]]
