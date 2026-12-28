"""MacBERT sequence tagging for CHIP-CDEE: typed BIO spans plus per-core tendency."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .data import sha256, write_json
from .expansion_data import read_json

TAGS = ("O", "B-CORE", "I-CORE", "B-CHAR", "I-CHAR", "B-ANAT", "I-ANAT")
TENDENCIES = ("", "否定", "不确定")


def normalize_tendency(value):
    value = (value or "").strip()
    return value if value in ("否定", "不确定") else ""


def build_labels(text, events):
    """Char-level BIO labels; normalized (non-substring) core names only give tendency supervision."""
    labels = ["O"] * len(text)
    core_targets = []
    for event in events:
        core = event["core_name"]
        start = text.find(core)
        if start >= 0:
            labels[start] = "B-CORE"
            for offset in range(start + 1, start + len(core)):
                labels[offset] = "I-CORE"
            core_targets.append((start, TENDENCIES.index(normalize_tendency(event["tendency"]))))
    for field, prefix in (("character", "CHAR"), ("anatomy_list", "ANAT")):
        for event in events:
            for item in event[field]:
                start = text.find(item)
                if start >= 0:
                    labels[start] = "B-" + prefix
                    for offset in range(start + 1, start + len(item)):
                        labels[offset] = "I-" + prefix
    return [TAGS.index(tag) for tag in labels], core_targets


def decode_rows(tag_ids, offsets):
    """Typed BIO decoding to char spans, plus the token index of each CORE span start."""
    spans = {"CORE": [], "CHAR": [], "ANAT": []}
    core_tokens, current, kind = [], None, None
    for index, tag in enumerate(tag_ids):
        name = TAGS[tag]
        start_char, end_char = offsets[index] if index < len(offsets) else (0, 0)
        if name == "O" or start_char == end_char:
            if current is not None:
                spans[kind].append(tuple(current))
                current, kind = None, None
            continue
        prefix, label = name.split("-", 1)
        if prefix == "B" or label != kind or current is None:
            if current is not None:
                spans[kind].append(tuple(current))
            current, kind = [start_char, end_char], label
            if label == "CORE":
                core_tokens.append(index)
        else:
            current[1] = end_char
    if current is not None:
        spans[kind].append(tuple(current))
    return spans, core_tokens


def events_from_prediction(spans, core_tokens, tendencies, text):
    """Each character/anatomy span belongs to its nearest core span only."""
    events = [{"core_name": text[start:end], "tendency": "", "character": [], "anatomy_list": []}
              for start, end in spans["CORE"]]
    for kind, key in (("CHAR", "character"), ("ANAT", "anatomy_list")):
        for cs, ce in spans[kind]:
            if not events:
                continue
            best_index, best_gap = 0, None
            for event_index, (start, end) in enumerate(spans["CORE"]):
                gap = max(start - ce, cs - end, 0)
                if best_gap is None or gap < best_gap:
                    best_index, best_gap = event_index, gap
            events[best_index][key].append(text[cs:ce])
    for index, (start, end) in enumerate(spans["CORE"]):
        events[index]["tendency"] = tendencies[index] if index < len(tendencies) else ""
        events[index]["character"] = sorted(set(events[index]["character"]))
        events[index]["anatomy_list"] = sorted(set(events[index]["anatomy_list"]))
    return events


def event_key(event):
    return (event["core_name"], event["tendency"], tuple(sorted(set(event["character"]))),
            tuple(sorted(set(event["anatomy_list"]))))


def strict_f1(pred_rows, gold_rows):
    tp = fp = fn = 0
    for pred, gold in zip(pred_rows, gold_rows):
        pred_set, gold_set = set(map(event_key, pred)), set(map(event_key, gold))
        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.}


class Tagger(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(base))
        hidden = self.encoder.config.hidden_size
        self.dropout = torch.nn.Dropout(.1)
        self.tagger = torch.nn.Linear(hidden, len(TAGS))
        self.tendency = torch.nn.Linear(hidden, len(TENDENCIES))

    def forward(self, input_ids, attention_mask):
        hidden = self.dropout(self.encoder(input_ids=input_ids,
                                           attention_mask=attention_mask).last_hidden_state)
        return hidden, self.tagger(hidden)


def fit(source, base, output, *, epochs=6, batch_size=16, learning_rate=2e-5, max_length=384,
        seed=42, memory_fraction=.5, early_stop=2):
    source, output = Path(source), Path(output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    started = time.time()
    splits = {key: read_json(source / f"CHIP-CDEE_{key}.json") for key in ("train", "dev", "test")}
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = Tagger(base).to(device)
    head_state = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}

    def encode_split(rows):
        encoded = tokenizer([row["text"] for row in rows], truncation=True, max_length=max_length,
                            return_offsets_mapping=True)
        labels, tendency_targets = [], []
        for index, row in enumerate(rows):
            offsets = encoded["offset_mapping"][index]
            tag_ids, core_targets = build_labels(row["text"], row["event"])
            # Token-level labels via offsets: subword tokens inherit their first char's tag.
            token_labels = [tag_ids[start] if start < len(tag_ids) else 0 for start, _ in offsets]
            labels.append(token_labels)
            tendency_targets.append(core_targets)
        return encoded, labels, tendency_targets

    train_encoded, train_labels, train_tendencies = encode_split(splits["train"])
    dev_encoded, _, _ = encode_split(splits["dev"])
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    total = epochs * (len(splits["train"]) // batch_size + 1)
    schedule = get_linear_schedule_with_warmup(optim, max(1, int(total * .1)), total)
    ce = torch.nn.CrossEntropyLoss()
    gold_dev = [row["event"] for row in splits["dev"]]

    def run_batches(rows, encoded, batch_size, compute_loss=False, collect=False, labels=None, tendency_targets=None):
        model.train(mode=compute_loss)
        decoded_rows, hidden_rows, losses = [], {}, []
        for start in range(0, len(rows), batch_size):
            indices = list(range(start, min(start + batch_size, len(rows))))
            maxlen = max(len(encoded["input_ids"][i]) for i in indices)
            input_ids = np.full((len(indices), maxlen), tokenizer.pad_token_id, dtype=np.int64)
            attention = np.zeros((len(indices), maxlen), dtype=np.int64)
            for bi, i in enumerate(indices):
                length = len(encoded["input_ids"][i])
                input_ids[bi, :length] = encoded["input_ids"][i][:length]
                attention[bi, :length] = encoded["attention_mask"][i][:length]
            inputs = {"input_ids": torch.from_numpy(input_ids).to(device),
                      "attention_mask": torch.from_numpy(attention).to(device)}
            optim.zero_grad(set_to_none=True)
            grad_context = torch.enable_grad() if compute_loss else torch.no_grad()
            with grad_context, torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                hidden, tag_logits = model(inputs["input_ids"], inputs["attention_mask"])
            if compute_loss:
                target = torch.full((len(indices), maxlen), -100, dtype=torch.long, device=device)
                for bi, i in enumerate(indices):
                    length = len(encoded["input_ids"][i])
                    target[bi, :length] = torch.tensor(labels[i][:length], device=device)
                loss = ce(tag_logits.view(-1, len(TAGS)), target.view(-1))
                reps, targets = [], []
                for bi, i in enumerate(indices):
                    for char_start, tend_index in tendency_targets[i]:
                        token_index = min(char_start + 1, hidden.size(1) - 1)
                        reps.append(hidden[bi, token_index])
                        targets.append(tend_index)
                if reps:
                    tendency_loss = ce(model.tendency(torch.stack(reps).float()),
                                       torch.tensor(targets, device=device))
                    loss = loss + tendency_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step()
                schedule.step()
                losses.append(float(loss.detach()))
            for bi, i in enumerate(indices):
                ids = tag_logits[bi].argmax(dim=-1).cpu().tolist()
                offsets = encoded["offset_mapping"][i][:len(ids)]
                spans, core_tokens = decode_rows(ids, offsets)
                decoded_rows.append((spans, core_tokens))
                if collect:
                    hidden_rows[i] = (hidden[bi].float().cpu(), core_tokens)
        return decoded_rows, hidden_rows, losses

    def assemble(rows, decoded_rows, hidden_rows):
        model.eval()
        results = []
        for row_index, row in enumerate(rows):
            spans, core_tokens = decoded_rows[row_index]
            tendencies = []
            if core_tokens:
                hidden_row, stored_tokens = hidden_rows[row_index]
                reps = torch.stack([hidden_row[min(token, hidden_row.size(0) - 1)]
                                    for token in core_tokens]).to(device)
                with torch.no_grad():
                    preds = model.tendency(reps).argmax(dim=-1).cpu().tolist()
                tendencies = [TENDENCIES[i] for i in preds]
            results.append(events_from_prediction(spans, core_tokens, tendencies, row["text"]))
        return results

    history, best, best_epoch = [], -1.0, 0
    print({"device": device, "train_records": len(splits["train"]), "epochs": epochs}, flush=True)
    for epoch in range(1, epochs + 1):
        _, _, losses = run_batches(splits["train"], train_encoded, batch_size,
                                   compute_loss=True, collect=False,
                                   labels=train_labels, tendency_targets=train_tendencies)
        dev_decoded, dev_hidden, _ = run_batches(splits["dev"], dev_encoded, batch_size,
                                                 compute_loss=False, collect=True)
        dev_pred = assemble(splits["dev"], dev_decoded, dev_hidden)
        metrics = strict_f1(dev_pred, gold_dev)
        record = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                  "dev_f1": metrics["f1"], "seconds": round(time.time() - started)}
        history.append(record)
        write_json(output / "history.json", history)
        print(record, flush=True)
        if metrics["f1"] > best:
            best, best_epoch = metrics["f1"], epoch
            checkpoint = output / "checkpoint"
            model.encoder.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            from safetensors.torch import save_file
            head_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
                          if not k.startswith("encoder.")}
            save_file(head_state, str(checkpoint / "heads.safetensors"))
            write_json(output / "dev_predictions.json", dev_pred)
            write_json(output / "metadata.json", {"model_type": "macbert_cdee_tagger", "epoch": epoch,
                                                  "tags": list(TAGS), "fit_split": "train",
                                                  "selection_split": "dev", "selected_f1": best})
            write_json(output / "metrics.json", {"evaluation_split": "dev", "selected": metrics,
                                                 "epoch": epoch})
        if epoch - best_epoch >= early_stop:
            break
    write_json(output / "training_config.json", {"seed": seed, "epochs": epochs, "actual_epochs": epoch,
                                                 "batch_size": batch_size, "learning_rate": learning_rate,
                                                 "max_length": max_length, "base_model": str(base),
                                                 "base_model_sha256": sha256(next(p for p in (Path(base) / "model.safetensors", Path(base) / "pytorch_model.bin") if p.exists()))})
    write_json(output / "data_audit.json", {"data_origin": "authenticated_tianchi_download",
                                            "fit_split": "train",
                                            "train_sha256": sha256(source / "CHIP-CDEE_train.json"),
                                            "dev_sha256": sha256(source / "CHIP-CDEE_dev.json"),
                                            "test_sha256": sha256(source / "CHIP-CDEE_test.json"),
                                            "train_count": len(splits["train"]), "test_labels_used": False})
    head_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("encoder.")}
    del model
    torch.cuda.empty_cache()
    model = Tagger(base).to(device)
    from safetensors.torch import load_file
    heads = load_file(str(output / "checkpoint" / "heads.safetensors"))
    state = model.state_dict()
    state.update({k: heads[k].to(device) for k in heads})
    model.load_state_dict(state)
    with torch.no_grad():
        encoder_state = AutoModel.from_pretrained(output / "checkpoint").state_dict()
        model.encoder.load_state_dict(encoder_state)
    model.eval()
    dev_decoded, dev_hidden, _ = run_batches(splits["dev"], dev_encoded, batch_size,
                                             compute_loss=False, collect=True)
    restored = assemble(splits["dev"], dev_decoded, dev_hidden)
    stored = json.loads((output / "dev_predictions.json").read_text())
    key = lambda row: sorted(map(event_key, row))
    if [key(row) for row in restored] != [key(row) for row in stored]:
        raise ValueError("Cold checkpoint reload changed dev predictions")
    write_json(output / "restore_verification.json", {"dev_predictions_identical": True,
                                                      "dev_count": len(splits["dev"]),
                                                      "dev_f1": best})
    test_encoded, _, _ = encode_split(splits["test"])
    test_decoded, test_hidden, _ = run_batches(splits["test"], test_encoded, batch_size,
                                               compute_loss=False, collect=True)
    test_pred = assemble(splits["test"], test_decoded, test_hidden)
    write_json(output / "CHIP-CDEE_test.json", [{"id": row["id"], "text": row["text"], "event": pred}
                                                for row, pred in zip(splits["test"], test_pred)])
    print({"completed": True, "dev_f1": best, "seconds": round(time.time() - started)}, flush=True)
