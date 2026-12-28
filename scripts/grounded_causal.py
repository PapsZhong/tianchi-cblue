"""Recover additional grounded causal relations from overlapping sentence windows."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import zipfile

from peft import PeftModel
import torch
from transformers import AutoTokenizer

from cblue_project.causal_linker import relation_key, score_edges
from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import decode
from ensemble_causal import load
from grounded_tree import DATA, V17, V17_HASH, WORK
from lead_evaluation import read
from refine_causal_confidence import augment, metrics
from refine_extraction import groups
from refine_uncertainty import paired_check
from train_instruction_extractor import generate, load_model

QWEN = Path("models/Qwen3-4B-Instruct-2507")
SOURCE = DATA / "raw/CMedCausal"
ADAPTER = Path("artifacts/iteration_20261118/causal_qwen/checkpoint")


def reference(split):
    if split == "test":
        if sha256(V17) != V17_HASH:
            raise ValueError("v17 archive mismatch")
        with zipfile.ZipFile(V17) as archive:
            return json.loads(archive.read("CMedCausal_test.json"))
    baseline = read(Path("artifacts/iteration_20261118/causal_hybrid/dev_predictions.json"))
    ck = Path("artifacts/alltasks_20261030/causal_macbert/checkpoint")
    scores = score_edges(
        load(ck, "cuda"),
        AutoTokenizer.from_pretrained(ck),
        [{"text": r["text"]} for r in baseline],
        384,
        8,
        "cuda",
        floor=-1.0,
    )
    return augment(baseline, scores, "balanced")


def offsets(text):
    sentences = [(m.start(), m.end()) for m in re.finditer(r"[^。！？!?；;]+[。！？!?；;]*", text)]
    intervals = set()
    for i, (a, b) in enumerate(sentences):
        # Keep both supporting sentences together while retaining exact original character offsets.
        stop = sentences[i + 1][1] if i + 1 < len(sentences) and sentences[i + 1][1] - a <= 220 else b
        if stop - a >= 8 and (a > 0 or stop < len(text)):
            intervals.add((a, stop))
    return sorted(intervals)


def shifted(rel, offset):
    obj = deepcopy(rel)

    def move(item):
        if "mention" in item:
            item["start_idx"] += offset
            item["end_idx"] += offset
        else:
            move(item["head"])
            move(item["tail"])

    move(obj)
    return obj


def infer(rows):
    items = [
        (j, a, {"text": row["text"][a:b]}) for j, row in enumerate(rows) for a, b in offsets(row["text"])
    ]
    items.sort(key=lambda v: len(v[2]["text"]))
    tok = AutoTokenizer.from_pretrained(QWEN)
    net = PeftModel.from_pretrained(load_model(QWEN), ADAPTER).merge_and_unload().eval()
    raw = generate(net, tok, "causal", [v[2] for v in items], 12, 768)
    values = [{} for _ in rows]
    votes = [Counter() for _ in rows]
    valid = 0
    for (idx, a, part), ans in zip(items, raw, strict=True):
        rec, ok = decode("causal", part, ans, {"text": part["text"], "relation_of_mention": []})
        valid += ok
        for r in rec["relation_of_mention"]:
            rel = shifted(r, a)
            key = relation_key(rel)
            values[idx][key] = rel
            votes[idx][key] += 1
    return [[[r, votes[i][key]] for key, r in row.items()] for i, row in enumerate(values)], {
        "windows": len(items),
        "parsed": valid,
    }


def add(baseline, windows, method):
    result = []
    for row, local in zip(baseline, windows, strict=True):
        out = {relation_key(r): r for r in row["relation_of_mention"]}
        for relation, n in local:
            kind = relation["relation"]
            if method == "v17":
                continue
            if method == "agreement" and n < 2:
                continue
            if method == "causal_agreement" and kind == 1 and n < 2:
                continue
            if method == "simple" and kind != 1:
                continue
            out.setdefault(relation_key(relation), relation)
        result.append({"text": row["text"], "relation_of_mention": list(out.values())})
    return result


def main(split):
    if split == "test" and not read(WORK / "causal_metrics.json")["accepted"]:
        raise ValueError("No validated causal candidate")
    base = reference(split)
    gold = read(SOURCE / f"CMedCausal_{split}.json")
    if [r["text"] for r in gold] != [r["text"] for r in base]:
        raise ValueError("Input mismatch")
    torch.cuda.empty_cache()
    local, diag = infer(base)
    write_json(WORK / f"causal_windows_{split}.json", local)
    if split == "test":
        best = read(WORK / "causal_metrics.json")["selected"]
        write_json(WORK / "CMedCausal_test.json", add(base, local, best))
        return
    slots = groups(gold)
    variants = {k: add(base, local, k) for k in ["v17", "agreement", "causal_agreement", "simple", "all"]}

    def calc(rows, ix):
        return metrics([rows[i] for i in ix], [gold[i] for i in ix])

    selection = {k: calc(v, slots["select"]) for k, v in variants.items()}
    winner = max(selection, key=lambda k: selection[k]["macro_f1"])
    scores = {
        k: {g: calc(variants[k], idx) for g, idx in slots.items()} for k in dict.fromkeys(["v17", winner])
    }
    ref, new = scores["v17"], scores[winner]
    if abs(ref["all"]["macro_f1"] - 0.33153112961267217) > 1e-8:
        raise ValueError("v17 causal dev replay mismatch")
    gain = {g: new[g]["macro_f1"] - ref[g]["macro_f1"] for g in slots}
    passed = (
        min(gain["select"], gain["check"]) > 0
        and gain["all"] >= 0.003
        and new["all"]["micro_f1"] >= ref["all"]["micro_f1"]
        and diag["parsed"] / diag["windows"] > 0.95
    )
    record = {
        "selected": winner,
        "selection": selection,
        "scores": scores,
        "gain": gain,
        "accepted": passed,
        "decoding": diag,
        "split_counts": {k: len(x) for k, x in slots.items()},
        "confirmation_bootstrap": paired_check(
            base,
            variants[winner],
            gold,
            slots["check"],
            expected=[ref["check"]["macro_f1"], new["check"]["macro_f1"]],
        ),
    }
    write_json(WORK / "causal_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    main(parser.parse_args().split)
