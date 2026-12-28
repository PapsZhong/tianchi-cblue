"""MacBERT span recognizer for nested CMeEE-V2 and flat IMCS-V2 entities.

Independent PyTorch implementation of GlobalPointer (Su et al., arXiv:2208.03054).
All public boundaries are character offsets, left closed and right open.
"""
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .data import sha256, write_json
from .expansion_data import bio_spans, read_json

SPAN_LABELS = {
    "cmeee": ("dis", "sym", "dru", "equ", "pro", "bod", "ite", "mic", "dep"),
    "imcs_ner": ("Symptom", "Drug", "Drug_Category", "Medical_Examination", "Operation"),
}


def load_span_rows(path, task, labeled=True):
    raw = read_json(path)
    if task == "cmeee":
        rows = [{"id": str(i), "text": r["text"],
                 "entities": [(e["start_idx"], e["end_idx"], e["type"])
                              for e in r.get("entities", [])] if labeled else []}
                for i, r in enumerate(raw)]
    else:
        rows = [{"id": f'{did}/{s["sentence_id"]}', "text": s["sentence"],
                 "entities": bio_spans(s["sentence"], s["BIO_label"]) if labeled else []}
                for did, d in raw.items() for s in d["dialogue"]]
    for row in rows:
        for start, end, label in row["entities"]:
            if not 0 <= start < end <= len(row["text"]) or label not in SPAN_LABELS[task]:
                raise ValueError(f'Invalid span in {row["id"]}: {(start, end, label)}')
    return rows


def make_windows(rows, max_length, overlap=64):
    width = max_length - 2
    if not 0 <= overlap < width:
        raise ValueError("overlap must be less than max_length - 2")
    windows = []
    for ri, row in enumerate(rows):
        for start in range(0, max(1, len(row["text"])), width - overlap):
            end = start + width
            windows.append({"row": ri, "offset": start, "text": row["text"][start:end],
                            "entities": [(a-start, b-start, k) for a, b, k in row["entities"]
                                         if start <= a < b <= end]})
            if end >= len(row["text"]):
                break
    return windows


def encode_windows(tokenizer, windows, max_length):
    return tokenizer([w["text"] for w in windows], truncation=True,
                     max_length=max_length, return_offsets_mapping=True)


def collate(tokenizer, encoded, windows, indices, labels, device, training=False):
    features = [{k: encoded[k][i] for k in ("input_ids", "attention_mask", "token_type_ids")
                 if k in encoded} for i in indices]
    tensors = {k: v.to(device) for k, v in tokenizer.pad(features, return_tensors="pt").items()}
    length = tensors["input_ids"].shape[1]
    # Build labels/masks on CPU, then transfer once. Per-character CUDA writes
    # launch thousands of tiny kernels per batch and dominate short-dialogue runs.
    valid = torch.zeros((len(indices), length), dtype=torch.bool)
    gold = torch.zeros((len(indices), len(labels), length, length)) if training else None
    for bi, wi in enumerate(indices):
        offsets = encoded["offset_mapping"][wi]
        for ti, (a, b) in enumerate(offsets):
            valid[bi, ti] = b > a
        if training:
            starts = {a: ti for ti, (a, b) in enumerate(offsets) if b > a}
            ends = {b: ti for ti, (a, b) in enumerate(offsets) if b > a}
            for a, b, kind in windows[wi]["entities"]:
                if a in starts and b in ends:
                    gold[bi, labels.index(kind), starts[a], ends[b]] = 1
    return tensors, valid.to(device), gold.to(device) if gold is not None else None


class SpanModel(nn.Module):
    def __init__(self, encoder, heads, head_size=64):
        super().__init__()
        self.encoder, self.heads, self.head_size = encoder, heads, head_size
        self.projection = nn.Linear(encoder.config.hidden_size, heads * head_size * 2)

    def forward(self, inputs, valid):
        h = self.encoder(**inputs).last_hidden_state
        b, length, _ = h.shape
        q, k = self.projection(h).reshape(b, length, self.heads, 2, self.head_size).unbind(3)
        angles = (torch.arange(length, device=h.device).float()[:, None] *
                  (10000 ** (-torch.arange(0, self.head_size, 2, device=h.device).float() / self.head_size)))
        cos, sin = angles.cos()[None, :, None, :], angles.sin()[None, :, None, :]
        def rotate(x):
            even, odd = x[..., ::2], x[..., 1::2]
            return torch.stack((even*cos-odd*sin, even*sin+odd*cos), dim=-1).flatten(-2)
        q, k = rotate(q), rotate(k)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.head_size)
        mask = valid[:, None, :, None] & valid[:, None, None, :]
        mask = mask & torch.ones((length, length), dtype=torch.bool, device=h.device).triu()[None, None]
        return logits.float().masked_fill(~mask, -1e12)


def multilabel_loss(logits, gold):
    scores, targets = logits.flatten(2), gold.flatten(2)
    signed = (1 - 2 * targets) * scores
    negative = signed - targets * 1e12
    positive = signed - (1-targets) * 1e12
    zero = torch.zeros_like(negative[..., :1])
    return (torch.logsumexp(torch.cat((negative, zero), -1), -1) +
            torch.logsumexp(torch.cat((positive, zero), -1), -1)).mean()


def flat_spans(scored):
    """Resolve overlaps for the BIO task by descending score, preserving char lengths."""
    selected, occupied = {}, set()
    for (start, end, kind), score in sorted(scored.items(), key=lambda x: (-x[1], x[0])):
        chars = set(range(start, end))
        if not occupied & chars:
            selected[start, end, kind] = score
            occupied |= chars
    return selected


def span_metrics(rows, scored, threshold=0., flat=False):
    tp = predicted = actual = 0
    counts = Counter()
    for row, candidates in zip(rows, scored):
        pred = {k: s for k, s in candidates.items() if s > threshold}
        if flat:
            pred = flat_spans(pred)
        gold = set(map(tuple, row["entities"]))
        pred = set(pred)
        tp += len(gold & pred); predicted += len(pred); actual += len(gold)
        for k in gold & pred: counts[k[2], "tp"] += 1
        for k in pred: counts[k[2], "p"] += 1
        for k in gold: counts[k[2], "g"] += 1
    return {"micro_f1": 2*tp/max(1, predicted+actual), "precision": tp/max(1, predicted),
            "recall": tp/max(1, actual), "tp": tp, "predicted": predicted, "gold": actual,
            "per_class": {k: 2*counts[k,"tp"]/max(1, counts[k,"p"]+counts[k,"g"])
                          for k in sorted({kind for kind, _ in counts})}}


@torch.inference_mode()
def predict_spans(model, tokenizer, rows, max_length, labels, batch_size, device,
                  minimum_score=-2.):
    windows = make_windows(rows, max_length)
    encoded = encode_windows(tokenizer, windows, max_length)
    results = [dict() for _ in rows]
    model.eval()
    for start in range(0, len(windows), batch_size):
        indices = list(range(start, min(start+batch_size, len(windows))))
        inputs, valid, _ = collate(tokenizer, encoded, windows, indices, labels, device)
        logits = model(inputs, valid)
        for bi, wi in enumerate(indices):
            hits = torch.nonzero(logits[bi] > minimum_score)
            values = logits[bi][tuple(hits.T)].cpu().tolist() if hits.numel() else []
            for (kind, a, b), score in zip(hits.cpu().tolist(), values):
                offset = windows[wi]["offset"]
                sa, eb = encoded["offset_mapping"][wi][a][0]+offset, encoded["offset_mapping"][wi][b][1]+offset
                key = sa, eb, labels[kind]
                target = results[windows[wi]["row"]]
                target[key] = max(target.get(key, -math.inf), score)
    return results


def train_span(train_path, dev_path, task, base, output, epochs=6, batch_size=16,
               max_length=256, seed=42, learning_rate=2e-5,
               data_origin="mirror_pending_official_comparison"):
    output = Path(output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    labels = SPAN_LABELS[task]
    train, dev = load_span_rows(train_path, task), load_span_rows(dev_path, task)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = SpanModel(AutoModel.from_pretrained(base), len(labels)).to("cuda")
    windows = make_windows(train, max_length)
    encoded = encode_windows(tokenizer, windows, max_length)
    represented = set()
    for wi, win in enumerate(windows):
        starts = {a for a,b in encoded["offset_mapping"][wi] if b>a}
        ends = {b for a,b in encoded["offset_mapping"][wi] if b>a}
        for a,b,k in win["entities"]:
            if a in starts and b in ends: represented.add((win["row"], a+win["offset"], b+win["offset"], k))
    total_gold = sum(len(set(map(tuple, r["entities"]))) for r in train)
    audit = {"train_sha256": sha256(train_path), "dev_sha256": sha256(dev_path),
             "train_rows": len(train), "dev_rows": len(dev), "training_windows": len(windows),
             "train_gold_entities": total_gold, "represented_entities": len(represented),
             "unrepresented_entities": total_gold-len(represented),
             "offset_convention": "exclusive character end", "data_origin": data_origin}
    write_json(output / "data_audit.json", audit)
    groups = []
    for head, lr in ((False, learning_rate), (True, learning_rate*10)):
        for decay in (0., .01):
            params = [p for n,p in model.named_parameters() if n.startswith("projection.") == head and
                      (not any(s in n.lower() for s in ("bias", "layernorm"))) == bool(decay)]
            if params: groups.append({"params": params, "lr": lr, "weight_decay": decay})
    optimizer = torch.optim.AdamW(groups)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1*epochs*math.ceil(len(windows)/batch_size)),
                                               epochs*math.ceil(len(windows)/batch_size))
    best, stale, history, rng = -1., 0, [], random.Random(seed)
    config = {"task": task, "model_type": "global_pointer", "labels": labels, "head_size": 64,
              "max_length": max_length, "overlap_chars": 64, "seed": seed, "epochs": epochs,
              "batch_size": batch_size, "encoder_learning_rate": learning_rate,
              "head_learning_rate": learning_rate*10, "precision": "bf16", "inference_precision": "fp32",
              "base": str(base), "threshold_candidates": [-1., 0., 1.],
              "selection": "best dev micro F1, thresholds selected on dev only",
              "pretrained_source": read_json(Path(base)/"source_model.json") if (Path(base)/"source_model.json").exists() else None}
    write_json(output / "training_config.json", config)
    from safetensors.torch import save_file
    for epoch in range(1, epochs+1):
        start = time.monotonic(); order = list(range(len(windows))); rng.shuffle(order)
        model.train(); loss_sum = 0
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset+batch_size]
            inputs, valid, gold = collate(tokenizer, encoded, windows, indices, labels, "cuda", True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = multilabel_loss(model(inputs, valid), gold)
            if not torch.isfinite(loss): raise ValueError("Nonfinite span loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); scheduler.step(); loss_sum += loss.item()*len(indices)
            if offset//batch_size % 200 == 0:
                print({"epoch": epoch, "step": offset//batch_size, "steps": math.ceil(len(order)/batch_size),
                       "loss": loss.item(), "seconds": round(time.monotonic()-start, 1)}, flush=True)
        scored = predict_spans(model, tokenizer, dev, max_length, labels, batch_size, "cuda")
        grid = [(t, span_metrics(dev, scored, t, task=="imcs_ner")) for t in config["threshold_candidates"]]
        threshold, metric = max(grid, key=lambda x: (x[1]["micro_f1"], -abs(x[0])))
        history.append({"epoch": epoch, "train_loss": loss_sum/len(windows), "threshold": threshold,
                        **metric, "seconds": time.monotonic()-start})
        print(history[-1], flush=True); write_json(output / "history.json", history)
        if metric["micro_f1"] > best:
            best, stale = metric["micro_f1"], 0
            model.encoder.save_pretrained(output / "checkpoint")
            tokenizer.save_pretrained(output / "checkpoint")
            save_file({k:v.detach().contiguous().cpu() for k,v in model.projection.state_dict().items()},
                      str(output / "checkpoint" / "span_head.safetensors"))
            write_json(output / "metadata.json", {**config, "best_epoch": epoch, "threshold": threshold,
                                                  "best_dev_score": best})
            write_json(output / "metrics.json", {"evaluation_split": "dev", **metric})
            write_json(output / "dev_predictions.json", [[[*k, v] for k,v in d.items() if v>threshold] for d in scored])
        else:
            stale += 1
            if stale >= 2: break
    return history


def load_span_model(directory, device="cuda"):
    from safetensors.torch import load_file
    directory = Path(directory); meta = read_json(directory / "metadata.json")
    model = SpanModel(AutoModel.from_pretrained(directory/"checkpoint"), len(meta["labels"]), meta["head_size"])
    model.projection.load_state_dict(load_file(str(directory/"checkpoint/span_head.safetensors")))
    return model.to(device).eval(), AutoTokenizer.from_pretrained(directory/"checkpoint"), meta
