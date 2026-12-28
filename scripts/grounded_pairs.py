"""Fine-tune a larger Chinese encoder on query pairs and test its marginal ensemble value."""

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
from sklearn.metrics import accuracy_score, f1_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from cblue_project.data import load_records, split_path, write_json
from cblue_project.tasks import get_task
from export_ensemble import ensemble_scores
from grounded_tree import V17, V17_HASH, WORK
from lead_evaluation import read

BASE = Path("models/chinese-macbert-large")
SEED = 1877


def records(task, split):
    return load_records(split_path(Path("data/raw"), task, split), task, require_labels=split != "test")


def model(task):
    torch.manual_seed(SEED)
    return AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(get_task(task).labels), torch_dtype=torch.bfloat16
    )


def fit(key):
    spec = get_task(key)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    net = (
        get_peft_model(
            model(key),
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
    rows = records(key, "train")
    texts = [(r[spec.fields[0]], r[spec.fields[1]]) for r in rows]
    a, b = zip(*texts, strict=True)
    tokens = tok(list(a), list(b), truncation=True, max_length=128)
    order = list(range(len(rows)))
    steps = math.ceil(len(order) / 24)
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 3, steps * 4)
    for epoch in range(4):
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), 24):
            ids = order[i : i + 24]
            batch = tok.pad([{k: v[j] for k, v in tokens.items()} for j in ids], return_tensors="pt").to(
                "cuda"
            )
            labels = torch.tensor([spec.labels.index(rows[j]["label"]) for j in ids], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(**batch, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(float(loss.detach()))
            if i % 6000 == 0:
                print("epoch", epoch + 1, "rows", i, "loss", np.mean(losses), flush=True)
    net.save_pretrained(WORK / (key + "_adapter"))
    write_json(
        WORK / (key + "_fit.json"),
        {
            "base": "hfl/chinese-macbert-large",
            "seed": SEED,
            "epochs": 4,
            "training_pairs": len(rows),
            "lora_rank": 16,
            "learning_rate": 1e-4,
        },
    )


@torch.inference_mode()
def scores(key, rows):
    spec = get_task(key)
    members = [
        Path(f"artifacts/macbert/{key}/macbert_seed42"),
        Path(f"artifacts/iteration_20261028/seed2026/{key}/macbert_seed2026"),
    ]
    _, old = ensemble_scores(members, rows, "cuda")
    tok = AutoTokenizer.from_pretrained(BASE)
    net = PeftModel.from_pretrained(model(key), WORK / (key + "_adapter")).cuda().eval()
    probs = []
    for start in range(0, len(rows), 64):
        part = rows[start : start + 64]
        batch = tok(
            [r[spec.fields[0]] for r in part],
            [r[spec.fields[1]] for r in part],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to("cuda")
        probs.extend(net(**batch).logits.float().softmax(-1).cpu().tolist())
    return old, np.array(probs)


def split_groups(rows, fields, symmetric):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        values = [row[k] for k in fields]
        key = json.dumps(sorted(values) if symmetric else values, ensure_ascii=False)
        groups[key].append(i)
    buckets = [[], []]
    for text in sorted(groups, key=lambda t: hashlib.sha256(t.encode()).digest()):
        min(buckets, key=len).extend(groups[text])
    return buckets


def run(key, split):
    spec = get_task(key)
    rows = records(key, split)
    old, new = scores(key, rows)
    if split == "test":
        m = read(WORK / (key + "_metrics.json"))
        if not m["accepted"]:
            raise ValueError("Candidate did not pass")
        if hashlib.sha256(V17.read_bytes()).hexdigest() != V17_HASH:
            raise ValueError("Unexpected v17 archive")
        name = spec.name + "_test.json"
        with zipfile.ZipFile(V17) as z:
            base = json.loads(z.read(name))
        labels = np.array(spec.labels)
        if [r["id"] for r in rows] != [r["id"] for r in base] or labels[old.argmax(1)].tolist() != [
            r["label"] for r in base
        ]:
            raise ValueError("v17 test predictions differ")
        w = m["selected_weight"]
        predictions = labels[((1 - w) * old + w * new).argmax(1)]
        write_json(WORK / name, [dict(r, label=y) for r, y in zip(base, predictions, strict=True)])
        return
    select, check = split_groups(rows, spec.fields, key == "sts")
    y = np.array([spec.labels.index(r["label"]) for r in rows])

    def metric(pred, ix):
        return float(
            accuracy_score(y[ix], pred[ix]) if key == "qqr" else f1_score(y[ix], pred[ix], average="macro")
        )

    options = {w: ((1 - w) * old + w * new).argmax(1) for w in (0.0, 0.33, 0.5, 0.67, 1.0)}
    selection = {w: metric(p, select) for w, p in options.items()}
    best = max(selection, key=selection.get)
    ref = options[0.0]
    before = read(Path("artifacts/reports/iteration_20261028") / (key + "_dev_selection.json"))[
        "candidates"
    ]["equal_ensemble"][spec.metric]
    if abs(before - metric(ref, list(range(len(rows))))) > 1e-7:
        raise ValueError("v17 dev reference mismatch")
    table = {
        str(w): {
            s: metric(options[w], ix)
            for s, ix in (("select", select), ("check", check), ("all", list(range(len(rows)))))
        }
        for w in dict.fromkeys((0.0, best))
    }
    gain = {s: table[str(best)][s] - table["0.0"][s] for s in table["0.0"]}
    result = {
        "selected_weight": best,
        "metric": spec.metric,
        "selection": selection,
        "scores": table,
        "gain": gain,
        "accepted": min(gain["select"], gain["check"]) > 0 and gain["all"] >= 0.002,
        "split_counts": [len(select), len(check)],
    }
    write_json(WORK / (key + "_metrics.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["sts", "qqr"])
    parser.add_argument("mode", choices=["fit", "dev", "test"])
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.key)
    else:
        if args.mode == "test" and not read(WORK / (args.key + "_metrics.json"))["accepted"]:
            raise ValueError("No validated pair candidate")
        run(args.key, args.mode)
