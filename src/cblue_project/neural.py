"""Optional BERT/MacBERT cross-encoder fine tuning with explicit train/dev separation."""
from contextlib import nullcontext
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .data import audit_dataset, load_split, write_json
from .evaluation import compute_metrics, save_evaluation
from .tasks import get_task


def dependencies():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers import get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("请先安装神经模型依赖：pip install -e '.[neural]'") from exc
    return torch, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def select_device(torch, requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("请求了 CUDA，但当前环境没有可用 CUDA 设备")
    return torch.device(requested)


def tokenize_rows(tokenizer, rows, task, max_length):
    args = [[r[field] for r in rows] for field in task.fields]
    return tokenizer(*args, padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def predict_batches(model, tokenizer, rows, task, max_length, batch_size, device):
    import torch
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            encoded = tokenize_rows(tokenizer, rows[start:start + batch_size], task, max_length)
            logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
            probabilities.extend(logits.softmax(dim=-1).cpu().tolist())
    predictions = [task.labels[int(np.argmax(p))] for p in probabilities]
    return predictions, probabilities


def train_neural(data_root, task_key, output, model_name="hfl/chinese-macbert-base",
                 epochs=3, batch_size=16, learning_rate=2e-5, max_length=128,
                 accumulation_steps=1, seed=42, device="auto", patience=2,
                 warmup_ratio=.1, weight_decay=.01, model_revision=None,
                 precision="fp32", log_steps=100):
    torch, AutoModel, AutoTokenizer, scheduler_factory = dependencies()
    task, output = get_task(task_key), Path(output)
    if (output / "metadata.json").exists() or (output / "checkpoint").exists():
        raise ValueError(f"已有模型，请使用新的输出目录：{output}")
    if min(epochs, batch_size, accumulation_steps, patience) < 1 or max_length < 8:
        raise ValueError("epochs/batch_size/accumulation_steps/patience 必须为正数，max_length >= 8")
    if learning_rate <= 0 or not 0 <= warmup_ratio <= 1 or weight_decay < 0:
        raise ValueError("learning_rate > 0，warmup_ratio ∈ [0,1]，weight_decay >= 0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    target = select_device(torch, device)
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision 必须为 fp32 或 bf16")
    if precision == "bf16" and (target.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 训练需要支持该精度的 CUDA 设备")
    if log_steps < 1:
        raise ValueError("log_steps 必须为正数")
    audit = audit_dataset(data_root, task_key)
    train, dev = load_split(data_root, task_key, "train"), load_split(data_root, task_key, "dev")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    model, loading_info = AutoModel.from_pretrained(
        model_name, revision=model_revision, num_labels=len(task.labels), output_loading_info=True,
        id2label=dict(enumerate(task.labels)), label2id={l: i for i, l in enumerate(task.labels)},
    )
    model.to(target)
    source_path = Path(model_name) / "source_model.json"
    pretrained_source = (json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file()
                         else {"model_name": str(model_name), "revision": model_revision})
    label2id = {label: i for i, label in enumerate(task.labels)}
    # Token count audit: truncation measured before padding/truncation and without labels.
    truncation_counts = {}
    for split, rows in (("train", train), ("dev", dev)):
        lengths = tokenizer(*[[r[f] for r in rows] for f in task.fields],
                            truncation=False, verbose=False)["input_ids"]
        truncation_counts[split] = sum(len(ids) > max_length for ids in lengths)
    # Standard AdamW: exclude normalization and bias parameters from weight decay.
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and
                    not any(t in n.lower() for t in ("bias", "layernorm", "layer_norm"))],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and
                    any(t in n.lower() for t in ("bias", "layernorm", "layer_norm"))], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)
    batches_per_epoch = math.ceil(len(train) / batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / accumulation_steps)
    total_steps = steps_per_epoch * epochs
    scheduler = scheduler_factory(optimizer, int(total_steps * warmup_ratio), total_steps)
    config = {
        "model_type": "transformer", "model_name": str(model_name), "epochs": epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "max_length": max_length,
        "accumulation_steps": accumulation_steps, "seed": seed, "device": str(target),
        "patience": patience, "warmup_ratio": warmup_ratio, "weight_decay": weight_decay,
        "truncated_samples": truncation_counts,
        "pretrained_source": pretrained_source, "loading_info": loading_info,
        "precision": precision, "inference_precision": "fp32",
        "gpu_name": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "note": "固定随机种子；不同硬件/库版本不保证逐位一致。",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_config.json", config)
    history, best_score, best_epoch, stale = [], -1.0, 0, 0
    rng = random.Random(seed)
    start_training = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch_index, offset in enumerate(range(0, len(order), batch_size)):
            batch = [train[i] for i in order[offset:offset + batch_size]]
            encoded = tokenize_rows(tokenizer, batch, task, max_length)
            encoded = {k: v.to(target) for k, v in encoded.items()}
            gold = torch.tensor([label2id[r["label"]] for r in batch], device=target)
            context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                       if precision == "bf16" else nullcontext())
            with context:
                loss = model(**encoded, labels=gold).loss
            loss_sum += float(loss.detach()) * len(batch)
            group_first_batch = (batch_index // accumulation_steps) * accumulation_steps
            group_end_batch = min(group_first_batch + accumulation_steps, batches_per_epoch)
            group_examples = min(group_end_batch * batch_size, len(train)) - group_first_batch * batch_size
            # Weight each microbatch by its actual sample count, including the final short group.
            (loss * len(batch) / group_examples).backward()
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (batch_index + 1) % log_steps == 0 or batch_index + 1 == batches_per_epoch:
                print({"task": task_key, "epoch": epoch + 1, "batch": batch_index + 1,
                       "batches": batches_per_epoch, "train_loss": loss_sum / (offset + len(batch)),
                       "elapsed_seconds": time.perf_counter() - epoch_start}, flush=True)
        predictions, _ = predict_batches(model, tokenizer, dev, task, max_length, batch_size, target)
        score = compute_metrics(dev, predictions, task_key)[task.metric]
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(train),
                        "dev_metric": task.metric, "dev_score": score,
                        "epoch_seconds": time.perf_counter() - epoch_start})
        print(history[-1], flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch + 1, 0
            model.save_pretrained(output / "checkpoint", safe_serialization=True)
            tokenizer.save_pretrained(output / "checkpoint")
        else:
            stale += 1
        write_json(output / "history.json", history)
        if stale >= patience:
            break
    train_seconds = time.perf_counter() - start_training
    # Release the training model and optimizer before reloading the best checkpoint.
    del optimizer, scheduler, groups, model
    if target.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModel.from_pretrained(output / "checkpoint").to(target)
    if target.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    predictions, _ = predict_batches(model, tokenizer, dev, task, max_length, batch_size, target)
    predict_seconds = time.perf_counter() - start
    config.update({"best_epoch": best_epoch, "epochs_completed": len(history), "best_dev_score": best_score})
    metrics = save_evaluation(output, dev, predictions, task_key, audit, config,
                              [r["label"] for r in train], train_seconds, predict_seconds)
    import transformers
    metrics["environment"].update({"torch": torch.__version__, "transformers": transformers.__version__})
    write_json(output / "metrics.json", metrics)
    write_json(output / "training_config.json", config)
    write_json(output / "metadata.json", {
        "task": task_key, "model_type": "transformer", "config": config,
        "data_origin": audit["data_origin"], "labels": list(task.labels),
        "score_type": "uncalibrated_softmax_probability",
    })
    return metrics
