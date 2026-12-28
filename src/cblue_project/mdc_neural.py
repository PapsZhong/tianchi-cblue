"""MacBERT four-class classifier for CHIP-MDCFNPC clinical-finding polarity."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .clinical_finding import LABELS, FILENAME, finding_rows, fill_predictions, read_dialogs, scores, validate_finding, write_jsonl
from .data import sha256, write_json


def weights_path(base):
    base = Path(base)
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (base / name).exists():
            return base / name
    raise FileNotFoundError("No weight file in " + str(base))


def batch_texts(tokenizer, rows, max_length=256):
    return tokenizer([r["near"] for r in rows], [r["context"] for r in rows], truncation="longest_first",
                     max_length=max_length, padding=True, return_tensors="pt")


@torch.no_grad()
def predict(model, tokenizer, rows, device, batch_size=64, max_length=256):
    model.eval()
    labels = []
    for start in range(0, len(rows), batch_size):
        inputs = batch_texts(tokenizer, rows[start:start + batch_size], max_length)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(input_ids=inputs["input_ids"].to(device),
                           attention_mask=inputs["attention_mask"].to(device)).logits
        labels.extend(int(i) for i in logits.argmax(dim=-1).cpu())
    return [LABELS[i] for i in labels]


def fit(source, base, output, *, epochs=4, batch_size=32, learning_rate=2e-5, max_length=256,
        seed=42, memory_fraction=.5, early_stop=2):
    source, output = Path(source), Path(output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    started = time.time()
    splits = {key: read_dialogs(source / f"CHIP-MDCFNPC_{key}.jsonl") for key in ("train", "dev", "test")}
    train = finding_rows(splits["train"])
    dev = finding_rows(splits["dev"])
    label_to_index = {name: index for index, name in enumerate(LABELS)}
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = AutoModelForSequenceClassification.from_pretrained(str(base), num_labels=len(LABELS)).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    total = epochs * (len(train) // batch_size + 1)
    schedule = get_linear_schedule_with_warmup(optim, max(1, int(total * .1)), total)
    gold_dev = [row["label"] for row in dev]
    best, best_epoch, history = -1.0, 0, []
    print({"device": device, "train_rows": len(train), "dev_rows": len(dev)}, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train))
        losses = []
        for start in range(0, len(order), batch_size):
            rows = [train[i] for i in order[start:start + batch_size]]
            inputs = batch_texts(tokenizer, rows, max_length)
            targets = torch.tensor([label_to_index[row["label"]] for row in rows], device=device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(input_ids=inputs["input_ids"].to(device),
                             attention_mask=inputs["attention_mask"].to(device),
                             labels=targets).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            schedule.step()
            losses.append(float(loss.detach()))
        dev_labels = predict(model, tokenizer, dev, device, max_length=max_length)
        dev_scores = scores(gold_dev, dev_labels)
        record = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                  "dev_macro_f1": dev_scores["macro_f1"], "dev_accuracy": dev_scores["accuracy"],
                  "seconds": round(time.time() - started)}
        history.append(record)
        write_json(output / "history.json", history)
        print(record, flush=True)
        if dev_scores["macro_f1"] > best:
            best, best_epoch = dev_scores["macro_f1"], epoch
            checkpoint = output / "checkpoint"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write_json(output / "dev_predictions.json", dev_labels)
            write_json(output / "metadata.json", {"model_type": "macbert_mdc_classifier",
                                                  "epoch": epoch, "max_length": max_length,
                                                  "labels": list(LABELS), "fit_split": "train",
                                                  "selection_split": "dev",
                                                  "selected_macro_f1": best})
            write_json(output / "metrics.json", {"evaluation_split": "dev", "selected": dev_scores,
                                                 "epoch": epoch})
        if epoch - best_epoch >= early_stop:
            break
    write_json(output / "training_config.json", {"seed": seed, "epochs": epochs, "actual_epochs": epoch,
                                                 "batch_size": batch_size, "learning_rate": learning_rate,
                                                 "max_length": max_length, "base_model": str(base),
                                                 "base_model_sha256": sha256(weights_path(base))})
    write_json(output / "data_audit.json", {"data_origin": "authenticated_tianchi_download",
                                            "fit_split": "train",
                                            "train_sha256": sha256(source / "CHIP-MDCFNPC_train.jsonl"),
                                            "dev_sha256": sha256(source / "CHIP-MDCFNPC_dev.jsonl"),
                                            "test_sha256": sha256(source / "CHIP-MDCFNPC_test.jsonl"),
                                            "train_rows": len(train), "test_labels_used": False})
    del model, optim
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(output / "checkpoint").to(device)
    restored = predict(model, tokenizer, dev, device, max_length=max_length)
    if restored != json.loads((output / "dev_predictions.json").read_text()):
        raise ValueError("Cold checkpoint reload changed dev predictions")
    test_rows = finding_rows(splits["test"], labeled=False)
    test_labels = predict(model, tokenizer, test_rows, device, max_length=max_length)
    prediction = output / FILENAME
    write_jsonl(prediction, fill_predictions(splits["test"], test_labels))
    verification = validate_finding(source / "CHIP-MDCFNPC_test.jsonl", prediction)
    verification["dev_predictions_identical"] = True
    write_json(output / "restore_verification.json", verification)
    print({"completed": True, "best_epoch": best_epoch, "dev_macro_f1": best,
           "seconds": round(time.time() - started)}, flush=True)
