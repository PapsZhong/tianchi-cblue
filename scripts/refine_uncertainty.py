"""Paired document bootstrap on the confirmation partition of each task."""

from copy import deepcopy

import numpy as np

from cblue_project.causal_linker import relation_key


def causal_counts(pred, gold):
    result = []
    for k in (1, 2, 3):
        p = {relation_key(r) for r in pred["relation_of_mention"] if r["relation"] == k}
        g = {relation_key(r) for r in gold["relation_of_mention"] if r["relation"] == k}
        result.append([len(p & g), len(p) + len(g)])
    return result


def tree_counts(pred, gold, compare):
    v = compare(deepcopy(pred["tree"]), deepcopy(gold["tree"]))
    return [v[5], v[6] + v[7], v[8], v[3] + v[4] + 2 * (v[10] + v[11])]


def paired_check(old, new, gold, indices, *, expected, tree_compare=None):
    def contributions(rows):
        if tree_compare is None:
            return np.asarray([causal_counts(rows[i], gold[i]) for i in indices])
        return np.asarray([tree_counts(rows[i], gold[i], tree_compare) for i in indices])

    def metric(total):
        if tree_compare is None:
            return (2 * total[..., 0] / np.maximum(1, total[..., 1])).mean(axis=-1)
        hit, paths, edit, maximum = total.T
        return 0.5 * (1 - edit / np.maximum(1, maximum) + 2 * (hit + 1e-6) / (paths + 2e-6))

    a, b = contributions(old), contributions(new)
    measured = [float(metric(v.sum(axis=0, keepdims=True))[0]) for v in (a, b)]
    if not np.allclose(measured, expected, rtol=0, atol=1e-8):
        raise ValueError(
            f"Bootstrap sufficient statistics differ from the scorer: {measured} vs {expected}"
        )
    draw = np.random.default_rng(20261120).integers(len(indices), size=(4000, len(indices)))
    differences = metric(b[draw].sum(axis=1)) - metric(a[draw].sum(axis=1))
    return {
        "documents": len(indices),
        "resamples": len(draw),
        "seed": 20261120,
        "delta": measured[1] - measured[0],
        "paired_95_interval": np.quantile(differences, [0.025, 0.975]).tolist(),
    }
