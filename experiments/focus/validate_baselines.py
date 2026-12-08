"""Compare bounded-memory implementations to explicit published definitions."""
import importlib.util
from pathlib import Path
import numpy as np
from baselines import largest_remainder, prism_scores, scal_scores
from runtime import atomic_json


def main():
    path = Path(__file__).parent / 'references/ScalSelect/scripts/cur.py'
    spec = importlib.util.spec_from_file_location('scalselect_reference', path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    results=[]
    for n, d in ((157, 19), (43, 71)):
        x = np.random.default_rng(n).normal(size=(n,d))
        x[:, 0] = 2
        g = x-x.mean(axis=0)
        g /= np.linalg.norm(g,axis=1,keepdims=True)
        matrix = g @ g.T
        explicit = (matrix.sum(axis=1)-np.diag(matrix))/(n-1)
        prism_error = float(np.max(np.abs(explicit-prism_scores(x, block=17))))
        assert prism_error < 1e-12
        a = ref.preprocess_matrix(x)
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        k = ref.select_k_singular_values(s, .9)
        expected = (u[:,:k]**2).sum(axis=1)
        scores, meta = scal_scores(x,block=17)
        err = float(np.max(np.abs(expected-scores)))
        assert k == meta['k'] and err < 1e-10
        results.append(dict(n=n,d=d,prism_max_error=prism_error,scal_max_error=err,k=int(k)))
    assert largest_remainder({'a':3,'b':3,'c':4}, 3)=={'a':1,'b':1,'c':1}
    atomic_json('/storage/zjs/res/selection_v2/reports/baseline_equivalence.json', dict(state='passed', tests=results))
    print(results)


if __name__ == '__main__':
    main()
