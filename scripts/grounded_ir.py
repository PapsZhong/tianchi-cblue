"""Adapt BGE to labelled KUAKE queries, then compare rank fusion on a fixed pool."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from cblue_project.data import write_json
from cblue_project.dense_retrieval import BiEncoder, embed, topk_scores
from cblue_project.medical_retrieval import read_tsv, reciprocal_rank_at_10
from lead_evaluation import halves, read
from rerank_bge_ir import rerank

OUT = Path("artifacts/grounded_20261120")
SOURCE = Path("data/alltasks_20261030/raw/KUAKE-IR")
BASE = Path("models/bge-reranker-base")
SEED = 1849


def mine():
    rng = random.Random(SEED)
    dense = Path("artifacts/boost_20261102/ir_dense")
    corpus = read_tsv(SOURCE / "corpus.tsv")
    matrix = np.load(dense / "corpus_embeddings.npy", mmap_mode="r")
    assert len(corpus) == len(matrix)
    labels = dict(read_tsv(SOURCE / "KUAKE-IR_train.tsv"))
    held = {
        s.strip()
        for name in ("KUAKE-IR_dev_query.txt", "KUAKE-IR_test.query.txt")
        for _, s in read_tsv(SOURCE / name)
    }
    rows = rng.sample(
        [
            (q, t)
            for q, t in read_tsv(SOURCE / "KUAKE-IR_train_query.txt")
            if q in labels and t.strip() not in held
        ],
        8192,
    )
    tokenizer = AutoTokenizer.from_pretrained("models/chinese-macbert-base")
    model = BiEncoder(dense / "checkpoint").cuda()
    vectors = embed(model, tokenizer, [t for _, t in rows], "cuda", 48, batch_size=128)
    _, indices = topk_scores(vectors, matrix, "cuda", topk=32, query_chunk=128, corpus_chunk=100000)
    result = []
    for (qid, text), hits in zip(rows, indices, strict=True):
        gold = labels[qid].split(",")
        negatives = [corpus[int(i)][0] for i in hits if corpus[int(i)][0] not in gold]
        result.append(
            [
                text,
                rng.choice(gold),
                rng.choice(negatives[:3]),
                rng.choice(negatives[3:10]),
                rng.choice(negatives[10:]),
            ]
        )
    write_json(OUT / "ir_train_groups.json", result)
    print("mined", len(result), flush=True)


def cross_encoder():
    return AutoModelForSequenceClassification.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, local_files_only=True
    )


def train():
    torch.manual_seed(SEED)
    rows = read(OUT / "ir_train_groups.json")
    wanted = {d for row in rows for d in row[1:]}
    docs = {d: t for d, t in read_tsv(SOURCE / "corpus.tsv") if d in wanted}
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = (
        get_peft_model(
            cross_encoder(),
            LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["query", "value"],
            ),
        )
        .cuda()
        .train()
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(optimizer, 40, len(rows) // 16)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    for i in range(0, len(rows), 8):
        part = rows[i : i + 8]
        batch = tokenizer(
            [r[0] for r in part for _ in r[1:]],
            [docs[d] for r in part for d in r[1:]],
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits.float().reshape(len(part), 4)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(part), device="cuda", dtype=torch.long)
            )
        (loss / 2).backward()
        if (i // 8) % 2 == 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if i % 1024 == 0:
            print("queries", i, "loss", loss.item(), flush=True)
    model.save_pretrained(OUT / "ir_adapter")
    write_json(
        OUT / "ir_fit.json",
        {
            "training_queries": len(rows),
            "source": "official KUAKE-IR train",
            "seed": SEED,
            "negatives_per_query": 3,
            "epochs": 1,
            "loss": "group softmax",
            "batch_queries": 16,
        },
    )


def ranks(split, variant):
    pool = read(Path(f"artifacts/rank2_20261119/ir_{split}_pool.json"))
    name = "KUAKE-IR_dev_query.txt" if split == "dev" else "KUAKE-IR_test.query.txt"
    qs = dict(read_tsv(SOURCE / name))
    wanted = {d for ds in pool.values() for d in ds}
    docs = {d: t for d, t in read_tsv(SOURCE / "corpus.tsv") if d in wanted}
    assert (
        qs.keys() == pool.keys()
        and wanted == docs.keys()
        and all(len(set(ds)) == len(ds) == 40 for ds in pool.values())
    )
    modelpath = BASE if variant == "base" else Path("models/bge-reranker-v2-m3")
    if variant == "adapted":
        modelpath = OUT / "ir_merged"
        if not modelpath.exists():
            merged = PeftModel.from_pretrained(cross_encoder(), OUT / "ir_adapter").merge_and_unload()
            merged.save_pretrained(modelpath)
            AutoTokenizer.from_pretrained(BASE).save_pretrained(modelpath)
            del merged
    result = rerank(qs, pool, docs, modelpath, depth=40, max_length=384 if variant == "m3" else 256)
    write_json(OUT / f"ir_{split}_{variant}.json", result)
    print("scored", split, variant, len(qs), flush=True)


def fusion(split):
    pool = read(Path(f"artifacts/rank2_20261119/ir_{split}_pool.json"))
    ranks = [read(OUT / f"ir_{split}_{v}.json") for v in ("base", "m3", "adapted")]
    weights = (0.0, 0.5, 1.0, 2.0)
    results = {str(w): {} for w in weights}
    for q, docs in pool.items():
        rr = [{d: 1 / (10 + i) for i, d in enumerate(r[q], 1)} for r in ranks]
        for w in weights:
            results[str(w)][q] = sorted(docs, key=lambda d: -(rr[0][d] + rr[1][d] + w * rr[2][d]))[:10]
    return results


def evaluate():
    qs = dict(read_tsv(SOURCE / "KUAKE-IR_dev_query.txt"))
    labels = {q: set(ids.split(",")) for q, ids in read_tsv(SOURCE / "KUAKE-IR_dev.tsv")}
    tune, hold = halves(list(qs.values()))
    scores = {
        w: np.array([reciprocal_rank_at_10(rows[q], labels[q]) for q in qs])
        for w, rows in fusion("dev").items()
    }
    ref = scores["0.0"]
    if abs(ref.mean() - 0.30225595238095243) > 1e-7:
        raise ValueError("v17 dev replay mismatch")
    selected = max(scores, key=lambda k: scores[k][tune].mean())
    delta = scores[selected] - ref
    tab = {
        k: {s: float(f.mean()) for s, f in [("select", v[tune]), ("check", v[hold]), ("all", v)]}
        for k, v in scores.items()
    }
    ci = np.quantile(
        np.random.default_rng(SEED).choice(delta[hold], (3000, len(hold))).mean(1), [0.025, 0.975]
    ).tolist()
    record = {
        "selected": selected,
        "accepted": bool(delta[tune].mean() > 0 and delta[hold].mean() > 0 and delta.mean() >= 0.003),
        "mrr_at_10": tab,
        "check_paired_95_interval": ci,
        "split_counts": [len(tune), len(hold)],
    }
    write_json(OUT / "ir_metrics.json", record)
    print(record, flush=True)


def export():
    import zipfile

    m = read(OUT / "ir_metrics.json")
    if not m["accepted"]:
        raise ValueError("IR candidate failed development gate")
    variants = fusion("test")
    order = dict(read_tsv(SOURCE / "KUAKE-IR_test.query.txt"))

    def dump(rows):
        return "".join(q + "\t" + ",".join(rows[q]) + "\n" for q in order).encode()

    with zipfile.ZipFile("submissions/cblue3_v17_causal_20261120.zip") as z:
        if dump(variants["0.0"]) != z.read("KUAKE-IR_test.tsv"):
            raise ValueError("v17 test replay mismatch")
    (OUT / "KUAKE-IR_test.tsv").write_bytes(dump(variants[m["selected"]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "rank", "evaluate", "export"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--variant", choices=["base", "m3", "adapted"], default="adapted")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit":
        if not (OUT / "ir_train_groups.json").exists():
            mine()
        train()
    elif args.mode == "rank":
        ranks(args.split, args.variant)
    elif args.mode == "evaluate":
        evaluate()
    else:
        export()
