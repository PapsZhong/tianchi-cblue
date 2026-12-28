"""Expand the deployed IR candidate pool and evaluate the two frozen BGE rerankers."""

import argparse
from pathlib import Path
import zipfile

import numpy as np

from cblue_project.data import sha256, write_json
from cblue_project.medical_retrieval import read_tsv, reciprocal_rank_at_10
from grounded_ir import BASE, OUT, SOURCE
from grounded_tree import V17, V17_HASH
from lead_evaluation import halves, read
from rerank_bge_ir import rerank

CANDIDATES = {"80": (80, 0.0), "140": (140, 0.0), "140_prior": (140, 0.25)}


def inputs(split):
    original = read(Path(f"artifacts/rank2_20261119/ir_{split}_pool.json"))
    extended = read(OUT / f"ir_{split}_wide.json")
    qs = dict(
        read_tsv(SOURCE / ("KUAKE-IR_dev_query.txt" if split == "dev" else "KUAKE-IR_test.query.txt"))
    )
    if original.keys() != qs.keys() or extended.keys() != qs.keys():
        raise ValueError("Mismatch in query coverage")
    pool = {q: list(dict.fromkeys(original[q] + extended[q]))[:140] for q in qs}
    if any(len(ds) < 80 or len(original[q]) != 40 for q, ds in pool.items()):
        raise ValueError("Unexpected candidate count")
    return qs, pool


def score(split, model):
    qs, pool = inputs(split)
    wanted = {d for docs in pool.values() for d in docs}
    texts = {d: t for d, t in read_tsv(SOURCE / "corpus.tsv") if d in wanted}
    path = BASE if model == "base" else Path("models/bge-reranker-v2-m3")
    ranks = rerank(qs, pool, texts, path, depth=140, max_length=256 if model == "base" else 384)
    write_json(OUT / f"ir_{split}_wide_{model}.json", ranks)


def fused(pool, ranks, depth, prior):
    out = {}
    for q, ds in pool.items():
        candidates = ds[:depth]
        keep = set(candidates)
        rr = {d: prior / (10 + i) for i, d in enumerate(candidates, 1)}
        for scores in ranks:
            subset = [d for d in scores[q] if d in keep]
            if set(subset) != keep:
                raise ValueError("Missing document scores")
            for i, d in enumerate(subset, 1):
                rr[d] += 1 / (10 + i)
        out[q] = sorted(candidates, key=lambda d: -rr[d])[:10]
    return out


def run(split):
    qs, pool = inputs(split)
    models = ["base", "m3"]
    ranks = [read(OUT / f"ir_{split}_wide_{name}.json") for name in models]
    if split == "test":
        metrics = read(OUT / "ir_depth_metrics.json")
        if not metrics["accepted"]:
            raise ValueError("Depth candidate did not pass")
        if sha256(V17) != V17_HASH:
            raise ValueError("v17 archive mismatch")
        with zipfile.ZipFile(V17) as z:
            reference = dict(line.split("\t") for line in z.read("KUAKE-IR_test.tsv").decode().splitlines())
        if reference.keys() != qs.keys() or any(
            not set(reference[q].split(",")) <= set(pool[q][:40]) for q in qs
        ):
            raise ValueError("v17 prediction and original pool mismatch")
        chosen = fused(pool, ranks, *CANDIDATES[metrics["selected"]])
        (OUT / "KUAKE-IR_test.tsv").write_text("".join(q + "\t" + ",".join(chosen[q]) + "\n" for q in qs))
        return
    oldranks = [read(OUT / f"ir_dev_{name}.json") for name in models]
    trials = {"v17": fused(pool, oldranks, 40, 0.0)}
    trials.update({k: fused(pool, ranks, *spec) for k, spec in CANDIDATES.items()})
    gold = {q: set(d.split(",")) for q, d in read_tsv(SOURCE / "KUAKE-IR_dev.tsv")}
    tune, hold = halves(list(qs.values()))
    scores = {
        k: np.array([reciprocal_rank_at_10(rows[q], gold[q]) for q in qs]) for k, rows in trials.items()
    }
    if abs(scores["v17"].mean() - 0.30225595238095243) > 1e-7:
        raise ValueError("v17 dev reference mismatch")
    winner = max(scores, key=lambda k: scores[k][tune].mean())
    tab = {
        k: {
            s: float(np.mean(v[ix]))
            for s, ix in [("select", tune), ("check", hold), ("all", list(range(len(qs))))]
        }
        for k, v in scores.items()
    }
    gain = scores[winner] - scores["v17"]
    passed = gain[tune].mean() > 0 and gain[hold].mean() > 0 and gain.mean() >= 0.003
    record = {
        "selected": winner,
        "accepted": bool(passed),
        "mrr_at_10": tab,
        "split_counts": [len(tune), len(hold)],
        "covered_queries": {
            str(n): sum(bool(set(ds[:n]) & gold[q]) for q, ds in pool.items()) for n in (40, 80, 140)
        },
        "check_paired_95_interval": np.quantile(
            np.random.default_rng(1807).choice(gain[hold], (3000, len(hold))).mean(1), [0.025, 0.975]
        ).tolist(),
    }
    write_json(OUT / "ir_depth_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("mode", choices=["base", "m3", "evaluate"])
    a = parser.parse_args()
    if a.split == "test" and not read(OUT / "ir_depth_metrics.json")["accepted"]:
        raise ValueError("No validated candidate")
    if a.mode == "evaluate":
        run(a.split)
    else:
        score(a.split, a.mode)
