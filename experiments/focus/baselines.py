"""Exact bounded-memory aggregate PRISM and Gram-based ScalSelect ranking.

Feature extraction provenance is a separate gate: feeding old last-layer mixed
features into these routines would not constitute PRISM-v5 or ScalSelect.
"""
import numpy as np


def prism_scores(features, block=4096):
    x = np.asanyarray(features)
    n, d = x.shape
    if n < 2:
        raise ValueError('Need at least two samples')
    mean = np.zeros(d, dtype=np.float64)
    for start in range(0, n, block):
        mean += np.asarray(x[start:start+block], dtype=np.float64).sum(axis=0)
    mean /= n
    def centered(start):
        g = np.asarray(x[start:start+block], dtype=np.float64) - mean
        norms = np.linalg.norm(g, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError('Zero centered representation needs explicit support status')
        return g / norms
    aggregate = np.zeros(d, dtype=np.float64)
    for start in range(0, n, block):
        aggregate += centered(start).sum(axis=0)
    scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, block):
        g = centered(start)
        scores[start:start+len(g)] = (g @ aggregate - 1.) / (n-1)
    return scores  # Lower average redundancy first.


def scal_scores(features, energy=.9, block=4096):
    x = np.asanyarray(features)
    n, d = x.shape
    mean = np.zeros(d, dtype=np.float64)
    for start in range(0, n, block):
        mean += np.asarray(x[start:start+block], dtype=np.float64).sum(axis=0)
    mean /= n
    var = np.zeros(d, dtype=np.float64)
    for start in range(0, n, block):
        var += ((np.asarray(x[start:start+block], dtype=np.float64) - mean)**2).sum(axis=0)
    std = np.sqrt(var/n)
    std[std == 0] = 1.
    def normalized(start):
        a = (np.asarray(x[start:start+block], dtype=np.float64) - mean) / std
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return a / norms
    gram = np.zeros((d, d), dtype=np.float64)
    for start in range(0, n, block):
        a = normalized(start)
        gram += a.T @ a
    eigenvalues, vectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.maximum(eigenvalues[order], 0), vectors[:, order]
    if eigenvalues.sum() <= 0:
        raise ValueError('Flat feature matrix')
    k = int(np.searchsorted(np.cumsum(eigenvalues)/eigenvalues.sum(), energy) + 1)
    if eigenvalues[k-1] <= eigenvalues[0] * 1e-12:
        raise ValueError('Numerically singular selected subspace')
    projection = vectors[:, :k] / np.sqrt(eigenvalues[:k])[None, :]
    scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, block):
        a = normalized(start)
        scores[start:start+len(a)] = ((a @ projection)**2).sum(axis=1)
    return scores, dict(k=k, eigenvalues=eigenvalues)


def largest_remainder(counts, budget):
    keys = sorted(counts)
    total = sum(counts.values())
    if not 0 <= budget <= total or total == 0:
        raise ValueError('Invalid budget')
    # Integer arithmetic avoids rounding changes for large pools.
    quotas = {k: counts[k]*budget//total for k in keys}
    order = sorted(keys, key=lambda k: (-(counts[k]*budget % total), k))
    for key in order[:budget-sum(quotas.values())]:
        quotas[key] += 1
    assert sum(quotas.values()) == budget
    return quotas
