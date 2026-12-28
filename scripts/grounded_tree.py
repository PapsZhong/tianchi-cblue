"""Learn labelled object spans from training trees and align them to Qwen tree nodes."""

import argparse
import hashlib
import json
import math
import random
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from cblue_project.data import write_json
from cblue_project.instruction_extraction import evaluate
from cblue_project.span_model import (
    SpanModel,
    collate,
    encode_windows,
    make_windows,
    multilabel_loss,
    predict_spans,
)
from lead_evaluation import read
from refine_extraction import groups

DATA = Path("data/alltasks_20261030")
SOURCE = DATA / "raw/Text2DT"
WORK = Path("artifacts/grounded_20261120")
BASE = Path("artifacts/top10_20261029/cmeee_converted_seed42/checkpoint")
LABELS = ("临床表现", "基本情况", "治疗方案", "治疗药物", "禁用药物", "用法用量")
ROLES = {"C": set(LABELS[:2]), "D": set(LABELS[2:])}
V17 = Path("submissions/cblue3_v17_causal_20261120.zip")
V17_HASH = "2107b2fb529e4873c6dcd31a2811552ca63f02913a5884fc781fe49771e62ac4"
SEED = 1873
LENGTH = 256


def backbone(tokenizer_path):
    return SpanModel(AutoModel.from_pretrained(tokenizer_path), len(LABELS)).cuda()


def annotated(rows):
    result = []
    for row in rows:
        text = row["text"]
        start = text.find("@") + 1
        spans = set()
        for node in row["tree"]:
            for _, rel, obj in node["triples"]:
                for m in re.finditer(re.escape(obj), text[start:]):
                    spans.add((start + m.start(), start + m.end(), rel))
        result.append({"text": text, "entities": sorted(spans)})
    return result


def train():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    rows = annotated(read(SOURCE / "Text2DT_train.json"))
    tok = AutoTokenizer.from_pretrained(BASE)
    model = backbone(BASE)
    windows = make_windows(rows, LENGTH)
    enc = encode_windows(tok, windows, LENGTH)
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.projection.parameters(), "lr": 2e-4},
        ],
        weight_decay=0.01,
    )
    epochs = 14
    sched = get_linear_schedule_with_warmup(opt, 25, epochs * math.ceil(len(rows) / 12))
    for epoch in range(epochs):
        model.train()
        indices = list(range(len(windows)))
        rng.shuffle(indices)
        losses = []
        for i in range(0, len(indices), 12):
            batch, valid, gold = collate(tok, enc, windows, indices[i : i + 12], LABELS, "cuda", True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = multilabel_loss(model(batch, valid), gold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
        print(epoch + 1, sum(losses) / len(losses), flush=True)
    ck = WORK / "tree_spans"
    model.encoder.save_pretrained(ck)
    tok.save_pretrained(ck)
    save_file(model.projection.cpu().state_dict(), str(ck / "projection.safetensors"))
    write_json(
        ck / "span_config.json",
        {
            "labels": LABELS,
            "epochs": epochs,
            "seed": SEED,
            "training_trees": len(rows),
            "training_spans": sum(len(r["entities"]) for r in rows),
            "encoder_initialization": str(BASE),
        },
    )


def spans(split):
    rows = [{"text": r["text"], "entities": []} for r in read(SOURCE / f"Text2DT_{split}.json")]
    ck = WORK / "tree_spans"
    model = backbone(ck)
    model.projection.load_state_dict(load_file(str(ck / "projection.safetensors")))
    tok = AutoTokenizer.from_pretrained(ck)
    values = predict_spans(model, tok, rows, LENGTH, LABELS, 12, "cuda", minimum_score=-1.0)
    write_json(
        WORK / f"tree_{split}_spans.json",
        [[[a, b, r, s] for (a, b, r), s in row.items()] for row in values],
    )


def occurrences(text, obj):
    return [(m.start(), m.end()) for m in re.finditer(re.escape(obj), text) if m.start() > text.find("@")]


def correct(row, scored, mode):
    tree = deepcopy(row["tree"])
    text = row["text"]
    spans = [(a, b, r, s) for a, b, r, s in scored if a > text.find("@")]
    if mode == "v17":
        return row
    cutoff = 2.5 if mode == "strict" else 1.0
    for node in tree:
        triples = []
        for sub, rel, obj in node["triples"]:
            hits = occurrences(text, obj)
            choices = []
            for a, b, r, s in spans:
                if r not in ROLES[node["role"]] or s < cutoff:
                    continue
                for left, right in hits:
                    overlap = max(0, min(b, right) - max(a, left)) / max(b - a, right - left)
                    if overlap < 0.55 or (r != rel and overlap < 0.95):
                        continue
                    choices.append((s + 2 * overlap, a, b, r))
            if choices:
                best = max(choices)
                original = max((s for a, b, r, s in spans if r == rel and (a, b) in hits), default=-1.0)
                if best[0] - 2 - original >= 1.5:
                    _, a, b, rel = best
                    obj = text[a:b]
            triple = [sub, rel, obj]
            if triple not in triples:
                triples.append(triple)
        node["triples"] = triples
    if mode == "extend":
        # Recover adjacent listed objects when a single node and subject explain the coordination.
        for a, b, rel, score in spans:
            if score < 2.5:
                continue
            obj = text[a:b]
            if any(t[2] == obj for n in tree for t in n["triples"]):
                continue
            owners = set()
            for idx, n in enumerate(tree):
                for sub, r, old in n["triples"]:
                    if r != rel:
                        continue
                    for left, right in occurrences(text, old):
                        gap = text[right:a] if right <= a else text[b:left] if b <= left else None
                        if gap is not None and re.fullmatch(
                            r"[、及或和与（(]|以及|例如|包括|[（(]例如", gap
                        ):
                            owners.add((idx, sub))
            if len(owners) == 1:
                idx, sub = owners.pop()
                tree[idx]["triples"].append([sub, rel, obj])
                if tree[idx]["logical_rel"] == "null":
                    tree[idx]["logical_rel"] = "or" if "或" in text[max(0, a - 2) : b + 2] else "and"
    for n in tree:
        if len(n["triples"]) <= 1:
            n["logical_rel"] = "null"
    return {"text": text, "tree": tree}


def run(split):
    data = read(SOURCE / f"Text2DT_{split}.json")
    if split == "dev":
        base = read(Path("artifacts/refine_20261120/tree_dev_baseline.json"))
    else:
        if hashlib.sha256(V17.read_bytes()).hexdigest() != V17_HASH:
            raise ValueError("v17 archive mismatch")
        with zipfile.ZipFile(V17) as z:
            base = json.loads(z.read("Text2DT_test.json"))
    if [r["text"] for r in base] != [r["text"] for r in data]:
        raise ValueError("Tree alignment mismatch")
    predictions = read(WORK / f"tree_{split}_spans.json")

    def apply(mode):
        return [correct(row, sp, mode) for row, sp in zip(base, predictions, strict=True)]

    if split == "test":
        gate = read(WORK / "text2dt_metrics.json")
        if not gate["accepted"]:
            raise ValueError("Tree candidate failed validation")
        write_json(WORK / "Text2DT_test.json", apply(gate["selected"]))
        return
    slots = groups(data)

    def score(rows, ids):
        m = evaluate("text2dt", [rows[i] for i in ids], [data[i] for i in ids], DATA)
        return {k: v for k, v in m.items() if k != "official_output"}

    variants = {mode: apply(mode) for mode in ("v17", "strict", "correct", "extend")}
    selection = {mode: score(rows, slots["select"]) for mode, rows in variants.items()}
    winner = max(selection, key=lambda k: selection[k]["tree_level_score"])
    results = {
        mode: {g: score(variants[mode], ix) for g, ix in slots.items()}
        for mode in dict.fromkeys(["v17", winner])
    }
    ref, new = results["v17"], results[winner]
    gains = {g: new[g]["tree_level_score"] - ref[g]["tree_level_score"] for g in slots}
    if abs(ref["all"]["tree_level_score"] - 0.6853021062997853) > 1e-8:
        raise ValueError("v17 tree dev replay mismatch")
    passed = (
        min(gains["select"], gains["check"]) > 0
        and gains["all"] >= 0.003
        and new["all"]["triplet_f1"] >= ref["all"]["triplet_f1"]
    )
    record = {
        "selection": selection,
        "selected": winner,
        "official_scores": results,
        "gain": gains,
        "accepted": passed,
        "split_counts": {k: len(v) for k, v in slots.items()},
    }
    write_json(WORK / "text2dt_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "dev", "test"])
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.mode == "fit":
        train()
    else:
        if a.mode == "test" and not read(WORK / "text2dt_metrics.json")["accepted"]:
            raise ValueError("No validated tree candidate")
        spans(a.mode)
        run(a.mode)
