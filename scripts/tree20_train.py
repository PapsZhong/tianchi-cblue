"""Train Text2DT adapters on compact targets and decode fixed development or test candidates."""

import argparse
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import decode as standard_decode, target
from lead_evaluation import read
from train_instruction_extractor import collate, inputs, load_model
from tree20_codec import PROMPTS, REPORT, SOURCE, SYSTEM, WORK, decode, encode, original

BASE4 = Path("models/Qwen3-4B-Instruct-2507")
BASE14 = Path("models/Qwen2.5-14B-Instruct")
DEPLOYED = Path("artifacts/iteration_20261118/text2dt_qwen/checkpoint")
# Each representation and schedule is fixed before development evaluation.
CONFIG = {
    "nested4": (BASE4, "nested", 6, 5e-5, 2013),
    "facts4": (BASE4, "inventory", 7, 6e-5, 2017),
    "nested14": (BASE14, "nested", 7, 1.2e-4, 2027),
    "native14": (BASE14, "native", 6, 1.0e-4, 2033),
}


def pretrained_revision(base):
    metadata = base / "source_model.json"
    if metadata.exists():
        return read(metadata)["revision"]
    if base != BASE14:
        raise FileNotFoundError(metadata)
    # A normal Hub snapshot contains publisher weights, without local download receipts.
    manifest = read(REPORT / "pretrained_14b.json")
    for item in manifest["verified_files"]:
        file = base / item["filename"]
        if file.stat().st_size != item["bytes"] or ("sha256" in item and sha256(file) != item["sha256"]):
            raise ValueError(f"Unexpected pretrained file: {file}")
    return manifest["revision"]


def backbone(path, training):
    if path == BASE4:
        return load_model(path)
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    net = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        quantization_config=config,
    )
    if training:
        net = prepare_model_for_kbit_training(
            net, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        net.get_input_embeddings().to(torch.bfloat16)
        net.get_output_embeddings().to(torch.bfloat16)
    return net


def prefix(tok, row, mode):
    if mode == "native":
        return inputs(tok, "text2dt", row)
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPTS[mode] + "\n原文：" + row["text"]},
        ],
        tokenize=True,
        add_generation_prompt=True,
    )


def train(name):
    base, fmt, epochs, lr, seed = CONFIG[name]
    out = WORK / name
    if (out / "fit.json").exists():
        raise ValueError("This run already completed")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    rows = read(SOURCE / "Text2DT_train.json")
    batches = []
    for row in rows:
        answer = target("text2dt", row) if fmt == "native" else encode(row, fmt)
        if fmt != "native" and decode(row["text"], answer, fmt)["tree"] != row["tree"]:
            raise ValueError("Lossy training encoding")
        head = prefix(tok, row, fmt)
        tail = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        batches.append((head + tail, [-100] * len(head) + tail))
    model = backbone(base, True)
    if base == BASE4:
        model = PeftModel.from_pretrained(model, DEPLOYED, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                bias="none",
            ),
        )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    steps = epochs * math.ceil(len(rows) / 8)
    sch = get_linear_schedule_with_warmup(opt, max(1, int(0.06 * steps)), steps)
    # Full BF16-vocabulary logits are memory intensive on long Chinese passages.
    micro = 1 if base == BASE14 else 2
    for epoch in range(1, epochs + 1):
        order = list(range(len(rows)))
        rng.shuffle(order)
        losses = []
        for st in range(0, len(order), 8):
            group = order[st : st + 8]
            for i in range(0, len(group), micro):
                chunk = [batches[j] for j in group[i : i + micro]]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=base == BASE14):
                    loss = model(**collate(chunk, tok.pad_token_id, "cuda"), use_cache=False).loss
                (loss * (len(chunk) / len(group))).backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
        print(name, epoch, round(sum(losses) / len(losses), 4), flush=True)
    model.save_pretrained(out / "adapter")
    write_json(
        out / "fit.json",
        {
            "name": name,
            "base": str(base),
            "revision": pretrained_revision(base),
            "format": fmt,
            "seed": seed,
            "epochs": epochs,
            "learning_rate": lr,
            "training_trees": len(rows),
            "effective_batch_size": 8,
            "training_sha256": sha256(SOURCE / "Text2DT_train.json"),
            "adapter_sha256": sha256(out / "adapter/adapter_model.safetensors"),
            "initial_adapter": str(DEPLOYED) if base == BASE4 else None,
            "quantization": "NF4" if base == BASE14 else "BF16",
        },
    )


def highest_valid(completions, row, fallback, mode):
    for rank, raw in enumerate(completions, 1):
        if mode == "native":
            prediction, ok = standard_decode("text2dt", row, raw, fallback)
            if ok:
                return prediction, rank
        else:
            try:
                return decode(row["text"], raw, mode), rank
            except (ValueError, TypeError, IndexError, KeyError, RecursionError):
                continue
    return fallback, 0


@torch.inference_mode()
def predict(name, split):
    base, fmt, *_ = CONFIG[name]
    if split == "test" and not read(REPORT / "validation.json")["accepted"]:
        raise ValueError("Development gate failed")
    out = WORK / name
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(backbone(base, False), out / "adapter").eval()
    rows = [{"text": r["text"]} for r in read(SOURCE / f"Text2DT_{split}.json")]
    old = original(split)
    if [r["text"] for r in old] != [r["text"] for r in rows]:
        raise ValueError("Source order mismatch")
    result = []
    accepted_beams = [0, 0, 0, 0]
    batchsize = 3 if base == BASE14 else 4
    for start in range(0, len(rows), batchsize):
        batch = rows[start : start + batchsize]
        tokens = tok.pad([{"input_ids": prefix(tok, r, fmt)} for r in batch], return_tensors="pt").to(
            "cuda"
        )
        answers = model.generate(
            **tokens,
            num_beams=3,
            num_return_sequences=3,
            do_sample=False,
            max_new_tokens=768,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            logits_to_keep=1,
        )
        completions = tok.batch_decode(answers[:, tokens.input_ids.shape[1] :], skip_special_tokens=True)
        for i, row in enumerate(batch):
            prediction, rank = highest_valid(completions[3 * i : 3 * i + 3], row, old[start + i], fmt)
            result.append(prediction)
            accepted_beams[rank] += 1
        if start % (batchsize * 5) == 0:
            print(name, split, len(result), flush=True)
    raw_valid = len(result) - accepted_beams[0]
    write_json(out / f"{split}.json", result)
    write_json(
        out / f"{split}_decode.json",
        {
            "trees": len(rows),
            "parsed": raw_valid,
            "fallback_to_v19": len(rows) - raw_valid,
            "first_valid_beam_counts": accepted_beams,
            "beam_width": 3,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=CONFIG)
    p.add_argument("action", choices=["fit", "dev", "test"])
    a = p.parse_args()
    if a.action == "fit":
        train(a.name)
    else:
        predict(a.name, a.action)
