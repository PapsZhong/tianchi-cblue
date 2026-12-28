"""Text-to-text seq2seq fine-tuning with dev-based selection and verified test export."""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from .data import sha256, write_json


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate(batch, tokenizer, device):
    input_ids, labels = zip(*batch)
    inputs = tokenizer.pad({"input_ids": list(input_ids)}, padding=True, return_tensors="pt")
    labels = tokenizer.pad({"input_ids": list(labels)}, padding=True, return_tensors="pt")["input_ids"]
    labels = labels.masked_fill(labels == tokenizer.pad_token_id, -100)
    return {k: v.to(device) for k, v in inputs.items()}, labels.to(device)


@torch.no_grad()
def generate(model, tokenizer, sources, device, max_target, num_beams, batch_size, dtype=torch.bfloat16):
    model.eval()
    outputs = []
    for start in range(0, len(sources), batch_size):
        chunk = tokenizer(sources[start:start + batch_size], return_tensors="pt",
                          padding=True, truncation=True, max_length=1024)
        chunk = {k: v.to(device) for k, v in chunk.items()
                 if k in ("input_ids", "attention_mask")}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
            generated = model.generate(**chunk, max_new_tokens=max_target, num_beams=num_beams)
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def fit_seq2seq(train_sources, train_targets, dev_sources, base, output, *, metric_fn,
                test_sources=None, test_writer=None, data_audit=None, model_purpose="",
                epochs=3, batch_size=32, accumulation_steps=1, learning_rate=2e-4, weight_decay=.01,
                max_source=512, max_target=160, seed=42, num_beams=4, warmup_ratio=.1,
                memory_fraction=.5, early_stop=2, eval_batch_size=16, label_smooth=.1):
    output = Path(output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and memory_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(base)).to(device)
    encoded = tokenizer(train_sources, truncation=True, max_length=max_source)
    targets = tokenizer(text_target=train_targets, truncation=True, max_length=max_target)
    train_pairs = [(ids, labs) for ids, labs in zip(encoded["input_ids"], targets["input_ids"])
                   if labs and labs[-1] != tokenizer.pad_token_id]
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total = epochs * math.ceil(len(train_pairs) / batch_size)
    schedule = get_linear_schedule_with_warmup(optim, max(1, int(total * warmup_ratio)), total)
    best, best_epoch, history, started = -1.0, 0, [], time.time()
    print({"device": device, "train_pairs": len(train_pairs), "epochs": epochs,
           "base": str(base)}, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train_pairs))
        losses = []
        optim.zero_grad(set_to_none=True)
        for step, index in enumerate(range(0, len(order), batch_size)):
            inputs, labels = collate([train_pairs[i] for i in order[index:index + batch_size]],
                                     tokenizer, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                # Labels drive the decoder shift; loss is recomputed with smoothing.
                logits = model(**inputs, labels=labels, use_cache=False).logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1),
                                       ignore_index=-100, label_smoothing=label_smooth or 0.0)
            (loss / accumulation_steps).backward()
            if (step + 1) % accumulation_steps == 0 or index + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                schedule.step()
                optim.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()) * accumulation_steps)
            if (step + 1) % 200 == 0:
                print({"epoch": epoch, "step": step + 1, "loss": round(np.mean(losses[-200:]), 4)},
                      flush=True)
        dev_raw = generate(model, tokenizer, dev_sources, device, max_target, num_beams, eval_batch_size)
        dev_score = metric_fn(dev_raw)
        record = {"epoch": epoch, "loss": float(np.mean(losses)),
                  "seconds": time.time() - started, "dev_metric": dev_score}
        history.append(record)
        write_json(output / "history.json", history)
        print(record, flush=True)
        if dev_score > best:
            best, best_epoch = dev_score, epoch
            checkpoint = output / "checkpoint"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write_json(output / "dev_raw_predictions.json", dev_raw)
            write_json(output / "metadata.json", {"model_type": "seq2seq", "purpose": model_purpose,
                                                  "epoch": epoch, "max_source": max_source,
                                                  "max_target": max_target, "num_beams": num_beams,
                                                  "fit_split": "train", "selection_split": "dev",
                                                  "selected_metric": dev_score})
            write_json(output / "metrics.json", {"evaluation_split": "dev", "selected": dev_score,
                                                 "epoch": epoch})
        if epoch - best_epoch >= early_stop:
            break
    write_json(output / "training_config.json", {
        "seed": seed, "epochs": epochs, "actual_epochs": epoch, "batch_size": batch_size,
        "accumulation_steps": accumulation_steps,
        "learning_rate": learning_rate, "max_source": max_source, "max_target": max_target,
        "num_beams": num_beams, "label_smoothing": label_smooth, "base_model": str(base),
        "base_model_sha256": sha256(Path(base) / "model.safetensors") if Path(base, "model.safetensors").exists() else None})
    if data_audit:
        write_json(output / "data_audit.json", data_audit)
    del model, optim
    if device == "cuda":
        torch.cuda.empty_cache()
    # Cold reload the selected checkpoint and reproduce dev output before any export.
    model = AutoModelForSeq2SeqLM.from_pretrained(output / "checkpoint").to(device)
    restored = generate(model, tokenizer, dev_sources, device, max_target, num_beams, eval_batch_size)
    if restored != json.loads((output / "dev_raw_predictions.json").read_text()):
        raise ValueError("Cold checkpoint reload changed dev predictions")
    verification = {"dev_predictions_identical": True, "dev_count": len(dev_sources),
                    "checkpoint_sha256": {p.name: sha256(p) for p in (output / "checkpoint").glob("*.safetensors")}}
    if test_sources is not None and test_writer is not None:
        test_raw = generate(model, tokenizer, test_sources, device, max_target, num_beams, eval_batch_size)
        test_writer(output, test_raw)
        verification["test_sources"] = len(test_sources)
    write_json(output / "restore_verification.json", verification)
    print({"completed": True, "best_epoch": best_epoch, "dev_metric": best,
           "seconds": time.time() - started}, flush=True)
    return best
