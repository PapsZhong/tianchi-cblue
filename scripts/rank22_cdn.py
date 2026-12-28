"""Rerank v21 ICD candidates by training a multilingual verifier on confusable diagnoses."""

import argparse
import hashlib
import json
import math
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from rank21_cdn import (
    MODELS,
    SOURCE,
    decode,
    dense_pool,
    load,
    make_pools,
    ranked_terms,
)
from rank21_cdn import (
    REPORT as V21,
)
from rank21_cdn import (
    WORK as PREV,
)
from rank21_qtr import BACKBONE
from train_seq2seq_tasks import read_json
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from cblue_project.data import sha256, write_json
from cblue_project.normalization import clean_term, term_metrics

WORK = Path("artifacts/rank22_20261125")
REPORT = Path("artifacts/reports/rank22_20261125")
CK = WORK / "adapter"


def verifier():
    return AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, torch_dtype=torch.bfloat16
    )


def fit():
    torch.manual_seed(2211)
    rng = random.Random(2211)
    rows = load("train")
    gold = [set(r["normalized_result"].split("##")) for r in rows]
    lex = joblib.load(MODELS / "cdn_lexical/retriever.joblib")
    texts = [r["text"] for r in rows]
    # Training-query aliases are excluded from lexical mining; the frozen dense encoder only supplies negatives.
    lexical = lex.retrieve(texts, top_k=24, alias_weight=0.0)
    dense = dense_pool(texts, lex.terms)
    torch.cuda.empty_cache()
    candidates = []
    for i, g in enumerate(gold):
        hard = list(
            dict.fromkeys(
                t for pair in zip(lexical[i], dense[i]) for t, _ in pair if t not in g
            )
        )
        candidates.append(hard)
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    net = (
        get_peft_model(
            verifier(),
            LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["query", "value"],
                modules_to_save=["classifier"],
            ),
        )
        .cuda()
        .train()
    )
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01
    )
    ids = list(range(len(rows)))
    batch_size = 8
    epochs = 3
    steps = math.ceil(len(ids) / batch_size) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    for epoch in range(epochs):
        rng.shuffle(ids)
        losses = []
        for st in range(0, len(ids), batch_size):
            group = ids[st : st + batch_size]
            queries = []
            terms = []
            flags = []
            weights = []
            for i in group:
                g = gold[i]
                pool = candidates[i]
                neg = list(
                    dict.fromkeys(
                        pool[:3]
                        + rng.sample(pool[3:], min(6, len(pool[3:])))
                        + [t for t in sorted(gold[rng.choice(group)]) if t not in g][:2]
                    )
                )
                options = sorted(g) + neg
                queries.extend([texts[i]] * len(options))
                terms.extend(options)
                flags.extend(t in g for t in options)
                weights.extend(0.5 / (len(g) if t in g else len(neg)) for t in options)
            batch = tok(
                queries,
                terms,
                padding=True,
                truncation=True,
                max_length=80,
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**batch).logits.flatten().float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    torch.tensor(flags, device="cuda", dtype=torch.float),
                    weight=torch.tensor(weights, device="cuda"),
                    reduction="sum",
                ) / len(group)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if st and st % 1600 == 0:
                print("epoch", epoch + 1, "rows", st, flush=True)
        print("epoch", epoch + 1, "loss", float(np.mean(losses)), flush=True)
    net.save_pretrained(CK)
    write_json(
        REPORT / "fit.json",
        {
            "seed": 2211,
            "epochs": epochs,
            "train_rows": len(rows),
            "train_sha256": sha256(SOURCE / "CHIP-CDN_train.json"),
            "pretrained_source": read_json(BACKBONE / "source_model.json").get(
                "revision"
            ),
            "adapter_sha256": sha256(CK / "adapter_model.safetensors"),
        },
    )


@torch.inference_mode()
def rescore(rows, pools, policy):
    net = PeftModel.from_pretrained(verifier(), CK).cuda().eval()
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    output = []
    for st in range(0, len(rows), 64):
        queries = []
        terms = []
        groups = []
        for i in range(st, min(st + 64, len(rows))):
            r = pools[i]
            ranked = ranked_terms(r, policy)
            old = {t: s for s, t in ranked}
            names = list(
                dict.fromkeys(
                    [t for _, t in ranked[:16]]
                    + [t for t, _ in r["dense"][:5]]
                    + r["gen"]
                )
            )
            groups.append([(t, min(1.0, old[t])) for t in names])
            queries.extend([rows[i]["text"]] * len(names))
            terms.extend(names)
        probabilities = []
        for i in range(0, len(terms), 96):
            batch = tok(
                queries[i : i + 96],
                terms[i : i + 96],
                padding=True,
                truncation=True,
                max_length=80,
                return_tensors="pt",
            ).to("cuda")
            probabilities.extend(
                net(**batch).logits.flatten().float().sigmoid().tolist()
            )
        j = 0
        for g in groups:
            output.append(
                [
                    (t, s, p)
                    for (t, s), p in zip(g, probabilities[j : j + len(g)], strict=True)
                ]
            )
            j += len(g)
        if st % 1280 == 0:
            print("scored", st + len(groups), flush=True)
    return output


def choose(scored, weight, threshold):
    result = []
    for row in scored:
        ranked = sorted(
            ((t, (1 - weight) * prior + weight * cross) for t, prior, cross in row),
            key=lambda x: -x[1],
        )
        result.append(
            [t for j, (t, p) in enumerate(ranked[:12]) if j == 0 or p >= threshold]
        )
    return result


def run(split):
    if split == "test" and not read_json(REPORT / "metrics.json")["accepted"]:
        raise ValueError("Development gate failed")
    rows = load(split)
    prev_pool = PREV / f"cdn_{split}_pool.json"
    if not prev_pool.is_file():
        write_json(prev_pool, make_pools(split))
    pools = read_json(prev_pool)
    if len(rows) != len(pools):
        raise ValueError("Candidate count mismatch")
    policy = read_json(V21 / "cdn_metrics.json")["selected"]
    old = [decode(r, policy) for r in pools]
    scores = rescore(rows, pools, policy)
    if split == "test":
        manifest = read_json(V21 / "submission_manifest.json")
        archive = Path("submissions") / manifest["filename"]
        if sha256(archive) != manifest["archive_sha256"]:
            raise ValueError("Unexpected v21 ZIP")
        with zipfile.ZipFile(archive) as z:
            official = json.loads(z.read("CHIP-CDN_test.json"))
        if [r["text"] for r in rows] != [r["text"] for r in official] or [
            "##".join(p) for p in old
        ] != [r["normalized_result"] for r in official]:
            raise ValueError("Cannot replay v21")
        selected = read_json(REPORT / "metrics.json")["policy"]
        preds = choose(scores, *selected)
        write_json(
            WORK / "CHIP-CDN_test.json",
            [
                {"text": r["text"], "normalized_result": "##".join(p)}
                for r, p in zip(rows, preds, strict=True)
            ],
        )
        return
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[clean_term(r["text"])].append(i)
    halves = [[], []]
    for q in sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest()):
        min(halves, key=len).extend(groups[q])
    train = {clean_term(r["text"]) for r in load("train")}
    ix = {
        "select": halves[0],
        "check": halves[1],
        "all": list(range(len(rows))),
        "unseen_check": [
            i for i in halves[1] if clean_term(rows[i]["text"]) not in train
        ],
    }

    def stats(outputs, indices):
        return term_metrics([rows[i] for i in indices], [outputs[i] for i in indices])

    before = {k: stats(old, ids) for k, ids in ix.items()}
    if (
        abs(
            before["all"]["micro_f1"]
            - read_json(V21 / "cdn_metrics.json")["candidate"]["all"]["micro_f1"]
        )
        > 1e-8
    ):
        raise ValueError("v21 dev replay mismatch")
    best = before["select"]["micro_f1"]
    winner = None
    for w in (0.35, 0.60, 0.85):
        for t in (0.45, 0.55, 0.65, 0.75, 0.85):
            pred = choose(scores, w, t)
            ev = stats(pred, ix["select"])
            if (
                ev["micro_f1"] > best
                and ev["precision"] >= before["select"]["precision"]
            ):
                best, winner = ev["micro_f1"], (w, t)
    pred = choose(scores, *winner) if winner else old
    after = {k: stats(pred, ids) for k, ids in ix.items()}
    gain = {k: s["micro_f1"] - before[k]["micro_f1"] for k, s in after.items()}
    confirm = set(ix["check"])
    groups = [indices for indices in groups.values() if indices[0] in confirm]
    counts = []
    for ids in groups:
        summary = []
        for outputs in (old, pred):
            m = stats(outputs, ids)
            summary.append([2 * m["tp"], m["gold"] + m["predicted"]])
        counts.append(summary)
    arr = np.array(counts)
    rng = np.random.default_rng(2211)
    deltas = []
    for _ in range(3000):
        sums = arr[rng.integers(len(arr), size=len(arr))].sum(axis=0)
        delta = sums[:, 0] / sums[:, 1]
        deltas.append(delta[1] - delta[0])
    ci = np.quantile(deltas, [0.025, 0.975]).tolist()
    accepted = (
        winner is not None
        and min(gain.values()) > 0
        and gain["all"] >= 0.007
        and after["all"]["precision"] >= before["all"]["precision"]
        and ci[0] > 0
    )
    record = {
        "policy": winner,
        "baseline": before,
        "candidate": after,
        "gain": gain,
        "paired_check_interval": ci,
        "split_counts": {k: len(v) for k, v in ix.items()},
        "accepted": accepted,
    }
    by_count = {}
    for label, multiple in (("single_term", False), ("multiple_terms", True)):
        ids = [
            i
            for i in ix["check"]
            if (len(set(rows[i]["normalized_result"].split("##"))) > 1) == multiple
        ]
        if ids:
            by_count[label] = {
                "rows": len(ids),
                "baseline": stats(old, ids),
                "candidate": stats(pred, ids),
            }
    record["confirmation_by_label_count"] = by_count
    record["dev_sha256"] = sha256(SOURCE / "CHIP-CDN_dev.json")
    write_json(REPORT / "metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "dev", "test"])
    a = p.parse_args()
    if a.action == "fit":
        fit()
    else:
        run(a.action)
