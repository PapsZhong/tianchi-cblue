"""Learn node-level edits from corrupted training trees with an existing Qwen adapter."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import zipfile

from peft import PeftModel
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import evaluate
from grounded_tree import DATA, LABELS, ROLES, SOURCE, V17, V17_HASH, WORK
from lead_evaluation import read
from refine_extraction import groups
from train_instruction_extractor import collate, load_model

BASE = Path("models/Qwen3-4B-Instruct-2507")
ADAPTER = Path("artifacts/iteration_20261118/text2dt_qwen/checkpoint")
SEED = 1861
SYSTEM = "从中文医学指南原文核对诊疗树指定节点。补全该节点的三元组，纠正实体边界和关系。只输出JSON三元组列表，逐字复制原文实体。"


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def prompt(tok, row, i, proposal):
    tree = row["tree"]
    anchors = [
        [n["role"], [t[2] for t in n["triples"]][:2]] if j != i else [n["role"], "待核对"]
        for j, n in enumerate(tree)
    ]
    content = (
        "原文："
        + row["text"]
        + "\n前序树："
        + compact(anchors)
        + "\n第"
        + str(i + 1)
        + "个节点，草稿："
        + compact(proposal)
    )
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
    )


def corrupt(row, i, rng):
    original = row["tree"][i]["triples"]
    draft = deepcopy(original)
    if rng.random() < 0.25 or not draft:
        return draft
    text = row["text"]
    for _ in range(rng.choice([1, 1, 2])):
        if not draft:
            break
        j = rng.randrange(len(draft))
        sub, rel, obj = draft[j]
        op = rng.choice(["drop", "boundary", "boundary", "relation", "insert"])
        if op == "drop" and len(draft) > 1:
            draft.pop(j)
        elif op == "boundary" and len(obj) > 1:
            a = text.find(obj, text.find("@") + 1)
            if a >= 0:
                left = max(text.find("@") + 1, min(a + len(obj) - 1, a + rng.choice([-2, -1, 0, 1, 2])))
                right = min(len(text), max(left + 1, a + len(obj) + rng.choice([-2, -1, 0, 1, 2])))
                draft[j][2] = text[left:right]
        elif op == "relation":
            valid = sorted(ROLES[row["tree"][i]["role"]] - {rel})
            if valid:
                draft[j][1] = rng.choice(valid)
        elif op == "insert":
            alternatives = [
                t
                for k, n in enumerate(row["tree"])
                if k != i and n["role"] == row["tree"][i]["role"]
                for t in n["triples"]
                if t not in draft
            ]
            if alternatives:
                draft.append(rng.choice(alternatives))
    return draft


def fit():
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = PeftModel.from_pretrained(load_model(BASE), ADAPTER, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    rows = read(SOURCE / "Text2DT_train.json")
    indices = [(j, i) for j, r in enumerate(rows) for i, n in enumerate(r["tree"]) if n["triples"]]
    steps = (len(indices) + 15) // 16
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    schedule = get_linear_schedule_with_warmup(opt, 20, steps * 3)
    for epoch in range(3):
        rng.shuffle(indices)
        examples = []
        for j, i in indices:
            row = rows[j]
            prefix = prompt(tok, row, i, corrupt(row, i, rng))
            ans = tok.encode(compact(row["tree"][i]["triples"]), add_special_tokens=False) + [
                tok.eos_token_id
            ]
            examples.append((prefix + ans, [-100] * len(prefix) + ans))
        for g in range(0, len(examples), 16):
            group = examples[g : g + 16]
            micros = [group[i : i + 2] for i in range(0, len(group), 2)]
            for batch in micros:
                loss = model(**collate(batch, tok.pad_token_id, "cuda")).loss
                (loss / len(micros)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            schedule.step()
            opt.zero_grad()
            if g % 320 == 0:
                print("epoch", epoch + 1, "nodes", g, "loss", float(loss.detach()), flush=True)
    model.save_pretrained(WORK / "node_adapter")
    write_json(
        WORK / "node_fit.json",
        {
            "trees": len(rows),
            "nonempty_nodes": len(indices),
            "epochs": 3,
            "seed": SEED,
            "base_adapter": str(ADAPTER),
        },
    )


def baseline(split):
    if split == "dev":
        return read(Path("artifacts/refine_20261120/tree_dev_baseline.json"))
    if sha256(V17) != V17_HASH:
        raise ValueError("Unexpected v17 ZIP")
    with zipfile.ZipFile(V17) as z:
        return json.loads(z.read("Text2DT_test.json"))


@torch.inference_mode()
def infer(split):
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(load_model(BASE), WORK / "node_adapter").eval()
    rows = baseline(split)
    items = [
        (j, i, prompt(tok, row, i, n["triples"]))
        for j, row in enumerate(rows)
        for i, n in enumerate(row["tree"])
        if n["triples"]
    ]
    items.sort(key=lambda x: len(x[2]))
    candidates = [[None for _ in r["tree"]] for r in rows]
    for start in range(0, len(items), 8):
        group = items[start : start + 8]
        batch = tok.pad([{"input_ids": ids} for _, _, ids in group], return_tensors="pt").to("cuda")
        out = model.generate(
            **batch,
            max_new_tokens=320,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        for (j, i, _), raw in zip(
            group,
            tok.batch_decode(out[:, batch.input_ids.shape[1] :], skip_special_tokens=True),
            strict=True,
        ):
            try:
                triples = json.loads(raw)
            except ValueError:
                continue
            if (
                isinstance(triples, list)
                and triples
                and all(
                    isinstance(t, list)
                    and len(t) == 3
                    and all(isinstance(v, str) and bool(v) for v in t)
                    and t[0] in rows[j]["text"]
                    and t[2] in rows[j]["text"]
                    and t[1] in LABELS
                    for t in triples
                )
            ):
                candidates[j][i] = triples
    write_json(WORK / f"node_{split}.json", candidates)


def apply(rows, pred, mode):
    out = deepcopy(rows)
    for row, nodes in zip(out, pred, strict=True):
        for n, proposal in zip(row["tree"], nodes, strict=True):
            if not proposal or mode == "baseline":
                continue
            old = set(map(tuple, n["triples"]))
            new = set(map(tuple, proposal))
            if new == old:
                continue
            if mode == "add" and not (old < new and len(new - old) == 1):
                continue
            if mode == "local" and (len(old - new) > 1 or len(new - old) > 1):
                continue
            n["triples"] = [list(t) for t in dict.fromkeys(map(tuple, proposal))]
            if len(new) <= 1:
                n["logical_rel"] = "null"
            elif n["logical_rel"] == "null":
                n["logical_rel"] = "and"
    return out


def evaluate_nodes(split):
    base = baseline(split)
    data = read(SOURCE / f"Text2DT_{split}.json")
    if [r["text"] for r in data] != [r["text"] for r in base]:
        raise ValueError("Input alignment mismatch")
    pred = read(WORK / f"node_{split}.json")
    if split == "test":
        gate = read(WORK / "node_metrics.json")
        if not gate["accepted"]:
            raise ValueError("Validation gate failed")
        write_json(WORK / "node" / "Text2DT_test.json", apply(base, pred, gate["selected"]))
        return
    slots = groups(data)

    def metric(rows, ids):
        result = evaluate("text2dt", [rows[i] for i in ids], [data[i] for i in ids], DATA)
        return {k: v for k, v in result.items() if k != "official_output"}

    variants = {m: apply(base, pred, m) for m in ["baseline", "add", "local", "full"]}
    selection = {m: metric(v, slots["select"]) for m, v in variants.items()}
    winner = max(selection, key=lambda m: selection[m]["tree_level_score"])
    results = {
        m: {g: metric(variants[m], ids) for g, ids in slots.items()}
        for m in dict.fromkeys(["baseline", winner])
    }
    new, ref = results[winner], results["baseline"]
    gain = {g: new[g]["tree_level_score"] - ref[g]["tree_level_score"] for g in slots}
    rec = {
        "selected": winner,
        "selection": selection,
        "official_scores": results,
        "gain": gain,
        "accepted": bool(
            min(gain["select"], gain["check"]) > 0
            and gain["all"] >= 0.003
            and new["all"]["triplet_f1"] >= ref["all"]["triplet_f1"]
        ),
    }
    write_json(WORK / "node_metrics.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "dev", "test"])
    mode = parser.parse_args().mode
    if mode == "fit":
        fit()
    else:
        if mode == "test" and not read(WORK / "node_metrics.json")["accepted"]:
            raise ValueError("Validation gate failed")
        infer(mode)
        evaluate_nodes(mode)
