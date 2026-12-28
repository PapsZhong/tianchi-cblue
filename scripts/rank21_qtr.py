"""Adapt a retrieval cross-encoder to KUAKE relevance grades and compare it to evaluated v20."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import zipfile
import numpy as np
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from cblue_project.data import sha256, write_json, split_path
from export_ensemble import ensemble_scores
from grounded_pairs import records
from rank21_mrg import WORK, REPORT, BASE
from train_seq2seq_tasks import read_json

BACKBONE = Path("models/bge-reranker-v2-m3")
OUT = WORK / "qtr_adapter"


def model():
    torch.manual_seed(2128)
    return AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, num_labels=4, ignore_mismatched_sizes=True, torch_dtype=torch.bfloat16
    )


def fit():
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    net = (
        get_peft_model(
            model(),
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
    rows = records("qtr", "train")
    encoded = tok(
        [r["query"] for r in rows],
        [r["title"] for r in rows],
        truncation=True,
        max_length=112,
    )
    order = list(range(len(rows)))
    rng = random.Random(2128)
    epochs = 3
    batch_size = 24
    steps = epochs * math.ceil(len(order) / batch_size)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1.1e-4, weight_decay=0.01
    )
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    for epoch in range(epochs):
        rng.shuffle(order)
        losses = []
        for st in range(0, len(order), batch_size):
            ids = order[st : st + batch_size]
            batch = tok.pad(
                [{k: v[j] for k, v in encoded.items()} for j in ids],
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**batch).logits.float()
                labels = torch.tensor(
                    [int(rows[j]["label"]) for j in ids], device="cuda"
                )
                loss = torch.nn.functional.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if st and st % 6000 == 0:
                print("epoch", epoch + 1, "rows", st, flush=True)
        print("epoch", epoch + 1, "loss", float(np.mean(losses)), flush=True)
    net.save_pretrained(OUT)
    write_json(
        REPORT / "qtr_fit.json",
        {
            "epochs": epochs,
            "seed": 2128,
            "train_pairs": len(rows),
            "train_sha256": sha256(split_path(Path("data/raw"), "qtr", "train")),
            "adapter_sha256": sha256(OUT / "adapter_model.safetensors"),
        },
    )


@torch.inference_mode()
def run(split):
    if split == "test" and not read_json(REPORT / "qtr_metrics.json")["accepted"]:
        raise ValueError("Development check failed")
    rows = records("qtr", split)
    members = [
        Path("artifacts/macbert/qtr/macbert_seed42"),
        Path("artifacts/iteration_20261028/seed2026/qtr/macbert_seed2026"),
    ]
    _, old = ensemble_scores(members, rows, "cuda")
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    net = PeftModel.from_pretrained(model(), OUT).cuda().eval()
    parts = []
    for st in range(0, len(rows), 48):
        chunk = rows[st : st + 48]
        batch = tok(
            [r["query"] for r in chunk],
            [r["title"] for r in chunk],
            padding=True,
            truncation=True,
            max_length=112,
            return_tensors="pt",
        ).to("cuda")
        parts.append(net(**batch).logits.float().softmax(-1).cpu().numpy())
    new = np.concatenate(parts)

    def predict(w):
        return ((1 - w) * old + w * new).argmax(1)

    if split == "test":
        with zipfile.ZipFile(BASE) as z:
            original = json.loads(z.read("KUAKE-QTR_test.json"))
        if [(r["id"], str(k)) for r, k in zip(rows, predict(0), strict=True)] != [
            (r["id"], r["label"]) for r in original
        ]:
            raise ValueError("v20 test replay mismatch")
        pred = predict(read_json(REPORT / "qtr_metrics.json")["weight"])
        write_json(
            WORK / "KUAKE-QTR_test.json",
            [dict(r, label=str(k)) for r, k in zip(original, pred, strict=True)],
        )
        return
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["query"].strip()].append(i)
    halves = [[], []]
    for key in sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest()):
        min(halves, key=len).extend(groups[key])
    train_pairs = {
        (r["query"].strip(), r["title"].strip()) for r in records("qtr", "train")
    }
    ix = {
        "select": halves[0],
        "check": halves[1],
        "all": list(range(len(rows))),
        "unseen_check": [
            i
            for i in halves[1]
            if (rows[i]["query"].strip(), rows[i]["title"].strip()) not in train_pairs
        ],
    }
    labels = np.array([int(r["label"]) for r in rows])

    def scores(w):
        p = predict(w)
        return {k: float((p[v] == labels[v]).mean()) for k, v in ix.items()}

    selection = {
        w: float((predict(w)[ix["select"]] == labels[ix["select"]]).mean())
        for w in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    best = max(selection, key=selection.get)
    before, after = scores(0), scores(best)
    if abs(before["all"] - 0.6793683487813251) > 1e-8:
        raise ValueError("v20 development replay mismatch")
    gain = {k: v - before[k] for k, v in after.items()}
    rec = dict(
        weight=best,
        selection=selection,
        baseline=before,
        candidate=after,
        gain=gain,
        counts={k: len(v) for k, v in ix.items()},
        accepted=min(gain.values()) > 0 and gain["all"] >= 0.003,
    )
    write_json(REPORT / "qtr_metrics.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "dev", "test"])
    a = parser.parse_args()
    if a.action == "fit":
        fit()
    else:
        run(a.action)
