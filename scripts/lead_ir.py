"""Compare two public cross-encoders on exactly the v14 candidate pools."""

import argparse
from pathlib import Path
import numpy as np
from cblue_project.data import write_json
from cblue_project.medical_retrieval import read_tsv, reciprocal_rank_at_10
from lead_evaluation import WORK, baseline_file, halves, read
from rerank_bge_ir import rerank


def rankings(project, split):
    pool = read(project / f"artifacts/rank2_20261119/ir_{split}_pool.json")
    root = project / "data/alltasks_20261030/raw/KUAKE-IR"
    name = "KUAKE-IR_dev_query.txt" if split == "dev" else "KUAKE-IR_test.query.txt"
    queries = dict(read_tsv(root / name))
    wanted = {d for ds in pool.values() for d in ds}
    assert queries.keys() == pool.keys() and all(len(set(v)) == len(v) == 40 for v in pool.values())
    texts = {}
    with (root / "corpus.tsv").open(encoding="utf-8-sig") as f:
        for line in f:
            doc, text = line.rstrip("\r\n").split("\t", 1)
            if doc in wanted:
                texts[doc] = text
    assert wanted == texts.keys()
    old = rerank(queries, pool, texts, project / "models/bge-reranker-base", depth=40)
    new = rerank(queries, pool, texts, project / "models/bge-reranker-v2-m3", depth=40, max_length=384)
    merged = {}
    for q in queries:
        a = {doc: 1 / (10 + i) for i, doc in enumerate(old[q], 1)}
        b = {doc: 1 / (10 + i) for i, doc in enumerate(new[q], 1)}
        merged[q] = sorted(pool[q], key=lambda d: -(a[d] + b[d]))[:10]
    return queries, {"base": old, "m3": new, "ensemble": merged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    p = parser.parse_args().project
    root = p / "data/alltasks_20261030/raw/KUAKE-IR"
    out = p / WORK
    queries, ranks = rankings(p, "dev")
    gold = {q: set(d.split(",")) for q, d in read_tsv(root / "KUAKE-IR_dev.tsv")}
    assert gold.keys() == queries.keys()
    scores = {
        k: np.array([reciprocal_rank_at_10(rows[q], gold[q]) for q in queries]) for k, rows in ranks.items()
    }
    baseline = scores["base"]
    published = read(p / "artifacts/reports/rank2_20261119/ir_metrics.json")["candidate"]
    if abs(baseline.mean() - published) > 0.00001:
        raise ValueError(f"v14 reference MRR mismatch: {baseline.mean()} vs {published}")
    tune, hold = halves(list(queries.values()))
    selected = max(scores, key=lambda k: scores[k][tune].mean())
    delta = scores[selected] - baseline
    ci = np.quantile(
        np.random.default_rng(42).choice(delta[hold], (3000, len(hold))).mean(axis=1), [0.025, 0.975]
    )
    tab = {
        k: {"tune": float(v[tune].mean()), "holdout": float(v[hold].mean()), "all": float(v.mean())}
        for k, v in scores.items()
    }
    accepted = selected != "base" and delta[hold].mean() > 0 and delta.mean() >= 0.005
    result = {
        "candidates": tab,
        "selected": selected,
        "accepted": bool(accepted),
        "heldout_paired_95_interval": ci.tolist(),
        "tune_count": len(tune),
        "holdout_count": len(hold),
        "fixed_pool_depth": 40,
    }
    write_json(out / "ir_metrics.json", result)
    print(result, flush=True)
    if not accepted:
        return
    queries, test = rankings(p, "test")
    previous = baseline_file(p, "KUAKE-IR_test.tsv").decode()
    old = "".join(q + "\t" + ",".join(test["base"][q][:10]) + "\n" for q in queries)
    if old != previous:
        raise ValueError("Replayed test baseline differs from v14")
    (out / "KUAKE-IR_test.tsv").write_text(
        "".join(q + "\t" + ",".join(test[selected][q][:10]) + "\n" for q in queries)
    )


if __name__ == "__main__":
    main()
