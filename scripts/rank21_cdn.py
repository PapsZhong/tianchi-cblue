"""Train a mention-to-ICD retriever and combine its candidates with the v20 verifier and T5."""

import argparse
import hashlib
import json
import math
import random
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from train_seq2seq_tasks import read_json
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from verify_export_expansion import rerank_decode

from cblue_project.data import sha256, write_json
from cblue_project.normalization import clean_term, term_metrics
from cblue_project.predict import Predictor

SOURCE = Path("data/top10_official_20261030/raw/CHIP-CDN")
MODELS = Path("artifacts/top10_20261029")
WORK = Path("artifacts/rank21_20261125")
REPORT = Path("artifacts/reports/rank21_20261125")
ENCODER = Path("models/chinese-macbert-base")
BASE = Path("submissions/cblue3_v20_text2dt_20261120.zip")
GEN = Path("artifacts/boost_20261102")


def load(split):
    return read_json(SOURCE / f"CHIP-CDN_{split}.json")


def vectors(model, tok, texts):
    inputs = tok(
        texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
    ).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = model(**inputs).last_hidden_state
    mask = inputs.attention_mask.unsqueeze(-1)
    return F.normalize((hid.float() * mask).sum(1) / mask.sum(1), dim=-1)


def fit():
    torch.manual_seed(2125)
    rng = random.Random(2125)
    train = load("train")
    lex = joblib.load(MODELS / "cdn_lexical/retriever.joblib")
    # Dictionary-only mining prevents an example from retrieving itself by its training alias.
    hard = lex.retrieve([r["text"] for r in train], top_k=18, alias_weight=0.0)
    targets = [set(r["normalized_result"].split("##")) for r in train]
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = math.ceil(len(train) / 32) * 5
    sched = get_linear_schedule_with_warmup(opt, round(0.06 * steps), steps)
    order = list(range(len(train)))
    for epoch in range(5):
        rng.shuffle(order)
        losses = []
        for st in range(0, len(order), 32):
            ids = order[st : st + 32]
            terms = set.union(*(targets[j] for j in ids))
            for j in ids:
                negatives = [t for t, _ in hard[j] if t not in targets[j]]
                terms.update(rng.sample(negatives, min(3, len(negatives))))
            terms = sorted(terms)
            q = vectors(model, tok, [train[j]["text"] for j in ids])
            t = vectors(model, tok, terms)
            logits = q @ t.T / 0.045
            pos = torch.tensor(
                [[term in targets[j] for term in terms] for j in ids], device="cuda"
            )
            # Every positive receives its own contrastive loss, competing only with negatives.
            neg = logits.masked_fill(pos, -torch.inf).logsumexp(1, keepdim=True)
            loss = (F.softplus(neg - logits) * pos).sum(1).div(pos.sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        print("epoch", epoch + 1, "loss", float(np.mean(losses)), flush=True)
    model.save_pretrained(WORK / "cdn_encoder")
    tok.save_pretrained(WORK / "cdn_encoder")
    write_json(
        REPORT / "cdn_fit.json",
        {
            "training_rows": len(train),
            "seed": 2125,
            "epochs": 5,
            "train_sha256": sha256(SOURCE / "CHIP-CDN_train.json"),
            "encoder_sha256": sha256(WORK / "cdn_encoder/model.safetensors"),
        },
    )


@torch.inference_mode()
def dense_pool(texts, terms):
    model = AutoModel.from_pretrained(WORK / "cdn_encoder").cuda().eval()
    tok = AutoTokenizer.from_pretrained(WORK / "cdn_encoder")

    def enc(items):
        return torch.cat(
            [vectors(model, tok, items[i : i + 128]) for i in range(0, len(items), 128)]
        )

    bank = enc(terms)
    pool = []
    for st in range(0, len(texts), 128):
        q = enc(texts[st : st + 128])
        values, indices = (q @ bank.T).topk(35)
        pool.extend(
            [
                [(terms[j], s) for j, s in zip(row, vs, strict=True)]
                for row, vs in zip(indices.tolist(), values.tolist(), strict=True)
            ]
        )
    return pool


def generative_proposals(split, texts):
    cache = WORK / f"cdn_t5_proposals_{split}.json"
    ordered_text_digest = hashlib.sha256(
        json.dumps(texts, ensure_ascii=False).encode()
    ).hexdigest()
    if cache.exists():
        item = read_json(cache)
        if item["ordered_text_digest"] != ordered_text_digest or len(
            item["terms"]
        ) != len(texts):
            raise ValueError("Saved T5 proposals do not match input texts")
        return item["terms"]
    if split == "dev":
        gen = read_json(GEN / "cdn_gen/dev_predictions.json")
    else:
        exported = read_json(GEN / "cdn_gen_export/CHIP-CDN_test.json")
        assert [r["text"] for r in exported] == texts
        gen = [r["normalized_result"].split("##") for r in exported]
    if len(gen) != len(texts):
        raise ValueError("T5 proposal count mismatch")
    write_json(cache, {"ordered_text_digest": ordered_text_digest, "terms": gen})
    return gen


def make_pools(split):
    rows = load(split)
    texts = [r["text"] for r in rows]
    lex = joblib.load(MODELS / "cdn_lexical/retriever.joblib")
    valid = set(lex.terms)
    base = lex.retrieve(texts, top_k=20, alias_weight=0.35)
    dense = dense_pool(texts, lex.terms)
    gen = generative_proposals(split, texts)
    parts = [
        [
            p.strip()
            for p in re.split(r"[，。；;、,＋+]|伴有|合并", s)
            if len(p.strip()) >= 2
        ]
        for s in texts
    ]
    fragments = sorted({p for s, ps in zip(texts, parts) for p in ps if p != s})
    fragment_terms = dict(zip(fragments, lex.retrieve(fragments, top_k=4), strict=True))
    model = Predictor(MODELS / "cdn_rerank_seed42", "cuda")
    result = []
    for st in range(0, len(rows), 80):
        bags = []
        pairs = []
        for i in range(st, min(st + 80, len(texts))):
            lexical = [t for t, _ in base[i]]
            proposals = list(
                dict.fromkeys(
                    lexical
                    + [t for t, _ in dense[i]]
                    + [t for t in gen[i] if t in valid]
                    + [
                        t
                        for p in parts[i]
                        for t, _ in fragment_terms.get(p, [])
                        if p != texts[i]
                    ]
                )
            )
            bags.append(proposals)
            pairs.extend({"text": texts[i], "candidate": t} for t in proposals)
        probs = iter(float(p["scores"]["1"]) for p in model.predict(pairs))
        for i, bag in enumerate(bags, st):
            result.append(
                {
                    "base": [t for t, _ in base[i]],
                    "dense": dense[i],
                    "gen": [t for t in gen[i] if t in valid],
                    "ce": {t: next(probs) for t in bag},
                }
            )
        if st % 1600 == 0:
            print(split, "processed", min(st + 80, len(rows)), flush=True)
    return result


def ranked_terms(row, policy):
    weight, gen_bonus, _ = policy
    dense = dict(row["dense"])
    best = max(dense.values())
    proposals = []
    for term, prob in row["ce"].items():
        sim = dense.get(term, -1)
        evidence = math.exp(min(0.0, (sim - best) / 0.10))
        value = (
            (1 - weight) * prob + weight * evidence + gen_bonus * (term in row["gen"])
        )
        proposals.append((value, term))
    return sorted(proposals, key=lambda r: -r[0])


def decode(row, policy):
    ce = row["ce"]
    if policy == "v20":
        base = row["base"]
        return rerank_decode([[(t, 0) for t in base]], [ce[t] for t in base], 0.65)[0]
    ranked = ranked_terms(row, policy)
    threshold = policy[2]
    return [t for i, (v, t) in enumerate(ranked[:12]) if i == 0 or v >= threshold]


def run(split):
    if split == "test" and not read_json(REPORT / "cdn_metrics.json")["accepted"]:
        raise ValueError("Development check failed")
    rows = load(split)
    cache = WORK / f"cdn_{split}_pool.json"
    if not cache.exists():
        write_json(cache, make_pools(split))
    pools = read_json(cache)
    old = [decode(r, "v20") for r in pools]
    if split == "test":
        with zipfile.ZipFile(BASE) as z:
            scored = json.loads(z.read("CHIP-CDN_test.json"))
        if [r["text"] for r in rows] != [r["text"] for r in scored] or [
            r["normalized_result"].split("##") for r in scored
        ] != old:
            raise ValueError("v20 test replay mismatch")
        policy = read_json(REPORT / "cdn_metrics.json")["selected"]
        write_json(
            WORK / "CHIP-CDN_test.json",
            [
                {"text": r["text"], "normalized_result": "##".join(decode(p, policy))}
                for r, p in zip(rows, pools, strict=True)
            ],
        )
        return
    group = {}
    for i, r in enumerate(rows):
        group.setdefault(clean_term(r["text"]), []).append(i)
    halves = [[], []]
    for key in sorted(group, key=lambda k: hashlib.sha256(k.encode()).digest()):
        min(halves, key=len).extend(group[key])
    folds = {"select": halves[0], "check": halves[1], "all": list(range(len(rows)))}

    def metrics(pred, idx):
        result = term_metrics([rows[i] for i in idx], [pred[i] for i in idx])
        result["sample_f1"] = float(
            np.mean(
                [
                    2
                    * len(set(pred[i]) & set(rows[i]["normalized_result"].split("##")))
                    / (
                        len(set(pred[i]))
                        + len(set(rows[i]["normalized_result"].split("##")))
                    )
                    for i in idx
                ]
            )
        )
        return result

    before = {k: metrics(old, ix) for k, ix in folds.items()}
    if abs(before["all"]["micro_f1"] - 0.6299776286353468) > 1e-8:
        raise ValueError("v20 dev replay mismatch")
    best = before["select"]["micro_f1"]
    selected = "v20"
    for w in (0.15, 0.35, 0.55):
        for bonus in (0.0, 0.18, 0.35):
            for th in (0.38, 0.52, 0.66):
                policy = (w, bonus, th)
                pred = [decode(r, policy) for r in pools]
                value = metrics(pred, folds["select"])["micro_f1"]
                if value > best:
                    best, selected = value, policy
    pred = [decode(r, selected) for r in pools]
    after = {k: metrics(pred, ix) for k, ix in folds.items()}
    gain = {k: after[k]["micro_f1"] - v["micro_f1"] for k, v in before.items()}
    record = {
        "selected": selected,
        "baseline": before,
        "candidate": after,
        "gain": gain,
        "split_counts": {k: len(v) for k, v in folds.items()},
        "accepted": min(gain.values()) > 0 and gain["all"] >= 0.003,
    }
    strata = {"single_term": [], "multiple_terms": []}
    for i in folds["check"]:
        multiple = len(set(rows[i]["normalized_result"].split("##"))) > 1
        strata["multiple_terms" if multiple else "single_term"].append(i)
    record["confirmation_by_label_count"] = {
        name: {"rows": len(ids), "v20": metrics(old, ids), "new": metrics(pred, ids)}
        for name, ids in strata.items()
        if ids
    }
    # Resample groups, preserving dependence between equivalent mention texts.
    confirm = set(folds["check"])
    groups = [ids for ids in group.values() if ids[0] in confirm]

    def grouped_counts(outputs, ids):
        counts = np.zeros(2)
        for i in ids:
            target = set(rows[i]["normalized_result"].split("##"))
            answers = set(outputs[i])
            counts += (2 * len(target & answers), len(target) + len(answers))
        return counts

    counts = np.asarray(
        [[grouped_counts(outputs, ids) for outputs in (old, pred)] for ids in groups]
    )
    rng = np.random.default_rng(2125)
    samples = []
    for _ in range(2000):
        totals = counts[rng.integers(len(groups), size=len(groups))].sum(axis=0)
        values = totals[:, 0] / totals[:, 1]
        samples.append(values[1] - values[0])
    record["paired_check_95_interval"] = np.quantile(samples, [0.025, 0.975]).tolist()
    write_json(REPORT / "cdn_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "dev", "test"])
    a = p.parse_args()
    if a.action == "fit":
        fit()
    else:
        run(a.action)
