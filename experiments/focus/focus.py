"""Float64 area-based focus. No display heatmap quantization in scoring."""
import numpy as np


def target_area(relevance, valid=None, fraction=0.1):
    r = np.asarray(relevance, dtype=np.float64)
    v = np.ones_like(r) if valid is None else np.asarray(valid, dtype=np.float64)
    if r.shape != v.shape or not 0 < fraction <= 1 or not np.isfinite(r).all():
        raise ValueError('Invalid relevance, valid mask, or fraction')
    if not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
        raise ValueError('Valid mask must contain finite area fractions in [0,1]')
    positive = (r > 0) & (v > 0)
    if not positive.any() or np.ptp(r[v > 0]) == 0:
        return None
    budget = min(float(v.sum()) * fraction, float(v[positive].sum()))
    order = np.argsort(r[positive], kind='stable')[::-1]
    values, weights = r[positive][order], v[positive][order]
    index = min(int(np.searchsorted(np.cumsum(weights), budget, side='left')), len(values)-1)
    threshold = values[index]
    above = positive & (r > threshold)
    tied = positive & (r == threshold)
    t = np.zeros_like(r)
    t[above] = v[above]
    remainder = max(0., budget - float(t.sum()))
    t[tied] = v[tied] * min(1., remainder / float(v[tied].sum()))
    return t


def project_area(mask, grid):
    """Exact rectangle-integral area resampling, including noninteger cells."""
    a = np.asarray(mask, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError('Expected 2-D mask')
    gh, gw = map(int, grid)
    if min(gh, gw) <= 0:
        raise ValueError('Invalid grid')
    def weights(n, m):
        edges = np.linspace(0, n, m + 1)
        lo, hi = np.arange(n), np.arange(n) + 1
        return np.maximum(0., np.minimum(edges[1:, None], hi) - np.maximum(edges[:-1, None], lo)) / (n/m)
    return weights(a.shape[0], gh) @ a @ weights(a.shape[1], gw).T


def layer_focus(attention, valid, target):
    a, v, t = [np.asarray(x, dtype=np.float64) for x in (attention, valid, target)]
    if a.shape[-1] != v.size or v.shape != t.shape:
        raise ValueError('Attention and actual patch grid mismatch')
    if not all(np.isfinite(x).all() for x in (a, v, t)) or np.any(a < 0) or np.any(t < 0) or np.any(t > v + 1e-12):
        raise ValueError('Invalid attention or masks')
    if v.sum() <= 0 or t.sum() <= 0:
        return None
    denominator = (a * v.ravel()).sum(axis=-1)
    if np.any(denominator <= 0):
        return None
    return (a * t.ravel()).sum(axis=-1) / denominator / (t.sum() / v.sum())


def image_mapping(input_ids, image_grid_thw, image_token_id, merge_size, mm_token_type_ids=None):
    ids = np.asarray(input_ids)
    if ids.ndim != 1:
        raise ValueError('Mapping expects one unpadded sample')
    positions = np.flatnonzero(ids == image_token_id)
    if mm_token_type_ids is not None and not np.array_equal(positions, np.flatnonzero(np.asarray(mm_token_type_ids) == 1)):
        raise ValueError('image token IDs disagree with modality type IDs')
    results, offset = [], 0
    for t, h, w in image_grid_thw:
        t, h, w = int(t), int(h), int(w)
        if t != 1 or h % merge_size or w % merge_size:
            raise ValueError('Only still image grids with complete merged cells are supported')
        grid = (h // merge_size, w // merge_size)
        size = grid[0] * grid[1]
        pos = positions[offset:offset+size]
        if len(pos) != size or (len(pos) > 1 and not np.all(np.diff(pos) == 1)):
            raise ValueError('Incomplete/noncontiguous image token block')
        results.append(dict(grid=grid, positions=pos))
        offset += size
    if offset != len(positions):
        raise ValueError('Grid/token count mismatch')
    return results
