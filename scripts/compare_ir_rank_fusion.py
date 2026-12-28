"""Compare the deployed hybrid with equal-weight reciprocal rank fusion on KUAKE-IR dev."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cblue_project.data import sha256, write_json
from cblue_project.dense_retrieval import BiEncoder, bm25_rank, embed, fuse, topk_scores
from cblue_project.medical_retrieval import read_tsv, reciprocal_rank_at_10


def reciprocal_rank_fusion(dense, sparse, depth=10):
    scores = defaultdict(float)
    for ranking in (dense, [doc for doc, _ in sparse]):
        for rank, doc in enumerate(ranking, 1):
            scores[doc] += 1 / (10 + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:depth]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dense-dir", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path, help="Write development comparison JSON")
    output.add_argument("--test-output", type=Path, help="Export RRF predictions for test queries")
    output.add_argument("--pool-output", type=Path, help="Export fused document candidates for reranking")
    parser.add_argument("--pool-depth", type=int, default=40, help="Number of fused candidates to export")
    parser.add_argument("--pool-split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    if args.pool_depth < 1:
        parser.error("--pool-depth must be positive")
    source = args.source
    dense_dir = args.dense_dir
    audit = json.loads((dense_dir / "data_audit.json").read_text())
    if sha256(source / "corpus.tsv") != audit["corpus_sha256"]:
        raise ValueError("Corpus differs from the dense index")
    with (source / "corpus.tsv").open(encoding="utf-8-sig") as handle:
        corpus_ids = [line.split("\t", 1)[0].strip() for line in handle if line.strip()]
    use_test = args.test_output or (args.pool_output and args.pool_split == "test")
    split_file = "KUAKE-IR_test.query.txt" if use_test else "KUAKE-IR_dev_query.txt"
    rows = read_tsv(source / split_file)
    if len({qid for qid, _ in rows}) != len(rows):
        raise ValueError("Duplicate query ID")
    texts = [text for _, text in rows]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = dense_dir / "checkpoint"
    model = BiEncoder(checkpoint).to(device)
    queries = embed(model, AutoTokenizer.from_pretrained(checkpoint), texts, device, 48)
    corpus = np.load(dense_dir / "corpus_embeddings.npy", mmap_mode="c")
    if len(corpus_ids) != len(corpus):
        raise ValueError("Corpus embedding count mismatch")
    _, indices = topk_scores(queries, corpus, device)
    dense = [[corpus_ids[i] for i in row] for row in indices]
    sparse_model = joblib.load(args.bm25)
    if sparse_model.ids != corpus_ids:
        raise ValueError("BM25 and dense corpus IDs do not match")
    sparse = bm25_rank(sparse_model, texts)
    depth = args.pool_depth if args.pool_output else 10
    candidate = [reciprocal_rank_fusion(d, s, depth) for d, s in zip(dense, sparse, strict=True)]
    if args.pool_output:
        write_json(args.pool_output, dict(zip((qid for qid, _ in rows), candidate, strict=True)))
        return
    if args.test_output:
        args.test_output.parent.mkdir(parents=True, exist_ok=True)
        with args.test_output.open("w", encoding="utf-8") as handle:
            for (qid, _), docs in zip(rows, candidate, strict=True):
                if len(set(docs)) != 10:
                    raise ValueError(f"Expected ten unique documents for {qid}")
                handle.write(f"{qid}\t{','.join(docs)}\n")
        return
    gold = {qid: set(docs.split(",")) for qid, docs in read_tsv(source / "KUAKE-IR_dev.tsv")}
    if {qid for qid, _ in rows} != gold.keys():
        raise ValueError("Development queries and judgments do not match")
    selected = json.loads((dense_dir / "metadata.json").read_text())["hybrid"]["selected"]
    baseline = fuse(dense, sparse, selected["alpha"])
    reference_scores = []
    candidate_scores = []
    top100_scores = []
    for (qid, _), old, new in zip(rows, baseline, candidate):
        relevant = gold[qid]
        reference_scores.append(reciprocal_rank_at_10(old, relevant))
        candidate_scores.append(reciprocal_rank_at_10(new, relevant))
        top100_scores.append(next((1 / i for i, doc in enumerate(old, 1) if doc in relevant), 0.0))
    delta = np.subtract(candidate_scores, reference_scores)
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(delta, size=(5000, len(rows))).mean(axis=1)
    write_json(args.output, {
        "split": "dev", "queries": len(rows), "dense_and_bm25_depth": 100,
        "reference_alpha": selected["alpha"], "candidate_rrf_k": 10,
        "baseline_mrr_at_10": float(np.mean(reference_scores)),
        "candidate_mrr_at_10": float(np.mean(candidate_scores)),
        "mean_paired_difference": float(delta.mean()),
        "paired_bootstrap_95_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "bootstrap_seed": 42, "bootstrap_samples": 5000,
        "queries_improved": int((delta > 0).sum()), "queries_regressed": int((delta < 0).sum()),
        "recomputed_baseline_mrr_at_100": float(np.mean(top100_scores)),
        "historical_baseline_logged_as_mrr_at_10": selected["mrr_at_10"],
        "dev_queries_sha256": sha256(source / "KUAKE-IR_dev_query.txt"),
        "dev_judgments_sha256": sha256(source / "KUAKE-IR_dev.tsv"),
    })


if __name__ == "__main__":
    main()
