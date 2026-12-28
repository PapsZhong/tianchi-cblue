"""Predict the normalization and assertion of a marked IMCS symptom using neighboring turns."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import zipfile

import joblib
import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from cblue_project.data import sha256, write_json
from cblue_project.expansion_data import bio_spans, read_json
from cblue_project.span_model import flat_spans
from refine_imcs_symptoms import (
    PRIORITY,
    assemble,
    grams,
    key,
    map_spans,
    scores,
    split_ids,
)
from rank21_mrg import SOURCE, BASE, WORK, REPORT

BASE_MODEL = Path("models/chinese-macbert-base")
OLD = Path("artifacts/rank2_20261119/symptom_models.joblib")
SPAN = Path("artifacts/top10_official_20261030/imcs_ner_seed42/dev_predictions.json")
CK = WORK / "sr_encoder"


def inputs(turns, i, a, b):
    turn = turns[i]
    text = turn["sentence"]
    marked = (
        turn["speaker"]
        + "："
        + text[max(0, a - 42) : a]
        + "【"
        + text[a:b]
        + "】"
        + text[b : b + 42]
    )
    context = " ".join(
        t["speaker"] + "：" + t["sentence"][:60]
        for j, t in enumerate(turns[max(i - 1, 0) : i + 3], max(i - 1, 0))
        if j != i
    )
    return marked, context


def mentions(dialogs, split):
    if split == "dev":
        rows = iter(read_json(SPAN))
    elif split == "test":
        with zipfile.ZipFile(BASE) as z:
            ner = json.loads(z.read("IMCS-V2-NER_test.json"))
    samples = []
    predicted = {}
    for did, dialog in dialogs.items():
        turns = dialog["dialogue"]
        for i, turn in enumerate(turns):
            sid = str(turn["sentence_id"])
            if split == "dev":
                spans = flat_spans({(a, b, t): v for a, b, t, v in next(rows)})
            else:
                spans = bio_spans(
                    turn["sentence"],
                    turn["BIO_label"] if split == "train" else ner[did][sid],
                )
            spans = [(a, b) for a, b, t in spans if t == "Symptom"]
            predicted[did, sid] = spans
            for j, (a, b) in enumerate(spans):
                pair = inputs(turns, i, a, b)
                if split == "train":
                    norm, state = turn["symptom_norm"][j], turn["symptom_type"][j]
                    if norm:
                        samples.append((pair, norm, int(state)))
                else:
                    samples.append((pair, did, sid, key(turn["sentence"][a:b])))
    return samples, predicted


def fit():
    train = read_json(SOURCE / "IMCS-V2_train.json")
    data, _ = mentions(train, "train")
    norms = sorted({n for _, n, _ in data})
    labels = {n: i for i, n in enumerate(norms)}
    rng = random.Random(2126)
    torch.manual_seed(2126)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    net = (
        AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=len(norms) + 3
        )
        .cuda()
        .train()
    )
    tokens = tok(
        [x[0][0] for x in data],
        [x[0][1] for x in data],
        max_length=160,
        truncation=True,
    )
    ids = list(range(len(data)))
    steps = math.ceil(len(ids) / 32) * 3
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    for epoch in range(3):
        rng.shuffle(ids)
        losses = []
        for st in range(0, len(ids), 32):
            chunk = ids[st : st + 32]
            batch = tok.pad(
                [{k: v[i] for k, v in tokens.items()} for i in chunk],
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**batch).logits.float()
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-3],
                    torch.tensor([labels[data[i][1]] for i in chunk], device="cuda"),
                )
                loss += torch.nn.functional.cross_entropy(
                    logits[:, -3:],
                    torch.tensor([data[i][2] for i in chunk], device="cuda"),
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        print("epoch", epoch + 1, "loss", float(np.mean(losses)), flush=True)
    net.save_pretrained(CK)
    tok.save_pretrained(CK)
    write_json(CK / "norms.json", norms)
    write_json(
        REPORT / "sr_fit.json",
        {
            "seed": 2126,
            "training_mentions": len(data),
            "training_dialogues": len(train),
            "normalization_labels": len(norms),
            "training_sha256": sha256(SOURCE / "IMCS-V2_train.json"),
            "checkpoint_sha256": sha256(CK / "model.safetensors"),
        },
    )


@torch.inference_mode()
def infer(data):
    tok = AutoTokenizer.from_pretrained(CK)
    model = AutoModelForSequenceClassification.from_pretrained(CK).cuda().eval()
    norms = read_json(CK / "norms.json")
    outputs = []
    for st in range(0, len(data), 64):
        part = data[st : st + 64]
        batch = tok(
            [r[0][0] for r in part],
            [r[0][1] for r in part],
            max_length=160,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits.float()
        prob, idx = logits[:, :-3].softmax(-1).max(-1)
        states = logits[:, -3:].argmax(-1).tolist()
        outputs.extend(
            (norms[i], p, str(s))
            for i, p, s in zip(idx.tolist(), prob.tolist(), states, strict=True)
        )
    return outputs


def run(split):
    if split == "test" and not read_json(REPORT / "sr_metrics.json")["accepted"]:
        raise ValueError("Development check failed")
    dialogs = read_json(SOURCE / f"IMCS-V2_{split}.json")
    data, spans = mentions(dialogs, split)
    old_classifier = joblib.load(OLD)
    aliases, norm_model, _ = old_classifier
    unknown = sorted({r[3] for r in data} - aliases.keys())
    fallback = {
        **aliases,
        **dict(
            zip(
                unknown,
                norm_model.predict([grams(s, "m=", 3) for s in unknown]),
                strict=True,
            )
        ),
    }
    empty = {
        k: {"global": {}, **{str(s["sentence_id"]): {} for s in d["dialogue"]}}
        for k, d in dialogs.items()
    }
    if split == "dev":
        old = assemble(
            dialogs, empty, map_spans(dialogs, spans, old_classifier), "span_only"
        )
    else:
        with zipfile.ZipFile(BASE) as z:
            old = json.loads(z.read("IMCS-V2-SR_test.json"))
        if old != assemble(
            dialogs, empty, map_spans(dialogs, spans, old_classifier), "span_only"
        ):
            raise ValueError("v20 test replay mismatch")
    outputs = infer(data)

    def candidate(threshold):
        pred = defaultdict(dict)
        for (_, did, sid, surface), (norm, prob, state) in zip(
            data, outputs, strict=True
        ):
            n = norm if prob >= threshold else fallback[surface]
            if PRIORITY[state] > PRIORITY.get(pred[did, sid].get(n), -1):
                pred[did, sid][n] = state
        return assemble(dialogs, empty, pred, "span_only")

    if split == "test":
        write_json(
            WORK / "IMCS-V2-SR_test.json",
            candidate(read_json(REPORT / "sr_metrics.json")["threshold"]),
        )
        return
    order = split_ids(dialogs)
    folds = {"select": order[::2], "check": order[1::2], "all": order}
    v20 = {k: scores(dialogs, old, ix) for k, ix in folds.items()}
    expected = read_json(Path("artifacts/reports/rank2_20261119/sr_metrics.json"))[
        "candidate_dev"
    ]
    if any(abs(v20["all"][k] - v) > 1e-8 for k, v in expected.items()):
        raise ValueError("v20 development replay mismatch")
    grid = {
        t: scores(dialogs, candidate(t), folds["select"])
        for t in (0.0, 0.5, 0.8, 0.95, 1.1)
    }
    threshold = max(grid, key=lambda t: sum(grid[t].values()))
    new = candidate(threshold)
    after = {k: scores(dialogs, new, ix) for k, ix in folds.items()}
    gain = {k: {n: v - v20[k][n] for n, v in s.items()} for k, s in after.items()}
    accepted = (
        all(min(g.values()) > 0 for g in gain.values())
        and min(gain["all"].values()) >= 0.003
    )
    record = dict(
        threshold=threshold,
        selection=grid,
        baseline=v20,
        candidate=after,
        gain=gain,
        accepted=accepted,
    )
    write_json(REPORT / "sr_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "dev", "test"])
    a = p.parse_args()
    if a.action == "fit":
        fit()
    else:
        run(a.action)
