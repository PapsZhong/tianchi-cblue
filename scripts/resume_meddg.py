"""Resume seq2seq training from a checkpoint with a fresh schedule into a new directory."""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cblue_project.data import sha256, write_json
from cblue_project.seq2seq_model import collate, generate, seed_everything
from train_seq2seq_tasks import meddg_pairs, read_json


def main():
    parser = argparse.ArgumentParser()
    for key in ("checkpoint", "source", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--entity-augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    checkpoint, source, output = Path(args.checkpoint), Path(args.source), Path(args.output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(.85)
    started = time.time()
    train = read_json(source / "MedDG_train.json")
    dev = read_json(source / "MedDG_dev.json")
    import importlib.util
    spec = importlib.util.spec_from_file_location("meddg_eval_resume2", source / "evaluate.py")
    evaluator_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator_module)

    def augment(source_text):
        hist = set()
        for surface, canonical in evaluator_module.entity_dict.items():
            if surface in source_text:
                hist.add(canonical)
        listed = "、".join(sorted(hist)) if hist else "无明确症状"
        return f"症状：{listed}\n{source_text}"

    entity_augment = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_meddg_resume", source / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    train_sources, train_targets = meddg_pairs(train)
    dev_sources = [augment("\n".join(r["history"])[-760:]) for r in dev]
    dev_gold = [r["output"].strip() for r in dev]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device)
    encoded = tokenizer(train_sources, truncation=True, max_length=448)
    targets = tokenizer(text_target=train_targets, truncation=True, max_length=96)
    pairs = [(ids, labs) for ids, labs in zip(encoded["input_ids"], targets["input_ids"])
             if labs and labs[-1] != tokenizer.pad_token_id]
    optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    total = args.epochs * (len(pairs) // (args.batch_size * args.accumulation_steps) + 1)
    schedule = get_linear_schedule_with_warmup(optim, max(1, int(total * .1)), total)
    history, best, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(pairs))
        losses = []
        optim.zero_grad(set_to_none=True)
        for step, index in enumerate(range(0, len(order), args.batch_size)):
            inputs, labels = collate([pairs[i] for i in order[index:index + args.batch_size]],
                                     tokenizer, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(**inputs, labels=labels, use_cache=False).logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1),
                                       ignore_index=-100, label_smoothing=.1)
            (loss / args.accumulation_steps).backward()
            if (step + 1) % args.accumulation_steps == 0 or index + args.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step()
                schedule.step()
                optim.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()) * args.accumulation_steps)
            if (step + 1) % 400 == 0:
                print({"epoch": epoch, "step": step + 1, "loss": round(float(np.mean(losses[-400:])), 4)},
                      flush=True)
        raw = generate(model, tokenizer, dev_sources, device, 96, 4, 32)
        f1, bleu = evaluator.clac_sentence_metric(list(dev_gold), [t.strip() for t in raw])
        score = (f1 + bleu) / 2
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "entity_f1": f1, "bleu": bleu,
                  "dev_metric": score, "seconds": time.time() - started}
        history.append(record)
        write_json(output / "history.json", history)
        print(record, flush=True)
        if score > best:
            best, best_epoch = score, epoch
            saved = output / "checkpoint"
            model.save_pretrained(saved)
            tokenizer.save_pretrained(saved)
            write_json(output / "dev_raw_predictions.json", raw)
            write_json(output / "metadata.json", {"model_type": "seq2seq", "purpose": "meddg_reply",
                                                  "epoch": epoch, "max_source": 448, "max_target": 96,
                                                  "num_beams": 4, "fit_split": "train",
                                                  "selection_split": "dev",
                                                  "selected_metric": score,
                                                  "resumed_from": str(checkpoint)})
            write_json(output / "metrics.json", {"evaluation_split": "dev", "selected": score,
                                                 "entity_f1": f1, "bleu_average": bleu, "epoch": epoch})
    write_json(output / "training_config.json", {"seed": args.seed, "epochs": args.epochs,
                                                 "batch_size": args.batch_size,
                                                 "accumulation_steps": args.accumulation_steps,
                                                 "learning_rate": args.learning_rate,
                                                 "resumed_from": str(checkpoint),
                                                 "resumed_from_best_dev": json.loads(
                                                     (checkpoint.parent / "metrics.json").read_text())["selected"]})
    model = AutoModelForSeq2SeqLM.from_pretrained(output / "checkpoint").to(device)
    restored = generate(model, tokenizer, dev_sources, device, 96, 4, 32)
    if restored != json.loads((output / "dev_raw_predictions.json").read_text()):
        raise ValueError("Cold checkpoint reload changed dev predictions")
    write_json(output / "restore_verification.json", {"dev_predictions_identical": True,
                                                      "dev_count": len(dev_sources)})
    test = read_json(source / "MedDG_test.json")
    test_sources = [augment("\n".join(r["history"])[-760:]) for r in test]
    test_raw = generate(model, tokenizer, test_sources, device, 96, 4, 32)
    write_json(output / "MedDG_test.json", [{"history": row["history"], "output": text.strip(),
                                             "id": row["id"]}
                                            for row, text in zip(test, test_raw)])
    print({"completed": True, "best_epoch": best_epoch, "dev_metric": best}, flush=True)


if __name__ == "__main__":
    main()
