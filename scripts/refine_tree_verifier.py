"""Fit a MacBERT listwise tree verifier using corruptions of official training trees."""

import argparse
from copy import deepcopy
from pathlib import Path
import random
import sys

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode, evaluate
from lead_evaluation import read
from refine_extraction import WORK, deployed, groups
from refine_uncertainty import paired_check


def subtree_end(nodes, start):
    slots = 1
    for pos in range(start, len(nodes)):
        slots += 1 if nodes[pos]["role"] == "C" else -1
        if slots == 0:
            return pos + 1
    raise ValueError("Unclosed preorder tree")


def serialize(tree):
    def visit(i):
        n = tree[i]
        sep = {"and": " 并且 ", "or": " 或者 ", "null": " "}[n["logical_rel"]]
        text = sep.join(" ".join(t) for t in n["triples"]) or "无"
        if n["role"] == "D":
            return "决策：" + text, i + 1
        left, j = visit(i + 1)
        right, k = visit(j)
        return "条件：" + text + " 成立〔" + left + "〕否则〔" + right + "〕", k

    text, end = visit(0)
    if end != len(tree):
        raise ValueError("Trailing nodes")
    return text


def corruptions(row):
    tree = row["tree"]
    variants = {}

    def add(candidate):
        if candidate != tree:
            variants[serialize(candidate)] = candidate

    for i, node in enumerate(tree):
        if node["role"] == "C":
            mid = subtree_end(tree, i + 1)
            end = subtree_end(tree, mid)
            add(tree[: i + 1] + tree[mid:end] + tree[i + 1 : mid] + tree[end:])
        if len(node["triples"]) > 1:
            n = deepcopy(tree)
            n[i]["logical_rel"] = "or" if node["logical_rel"] == "and" else "and"
            add(n)
            for j in range(len(node["triples"])):
                n = deepcopy(tree)
                n[i]["triples"].pop(j)
                if len(n[i]["triples"]) == 1:
                    n[i]["logical_rel"] = "null"
                add(n)
        for j, (subject, rel, obj) in enumerate(node["triples"]):
            alt = {
                "临床表现": "基本情况",
                "基本情况": "临床表现",
                "治疗药物": "治疗方案",
                "治疗方案": "治疗药物",
                "用法用量": "治疗方案",
                "禁用药物": "治疗药物",
            }[rel]
            n = deepcopy(tree)
            n[i]["triples"][j][1] = alt
            add(n)
            if len(obj) > 2:
                n = deepcopy(tree)
                n[i]["triples"][j][2] = obj[1:]
                add(n)
    return list(variants)


def values(model, tok, texts, trees):
    batch = tok(texts, trees, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**batch).logits[:, 0].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--load-trained", action="store_true", help="Reuse the saved verifier for development scoring"
    )
    args = parser.parse_args()
    project = args.project
    out = project / WORK
    cp = out / "verifier/checkpoint"
    data = project / "data/alltasks_20261030"
    src = data / "raw/Text2DT"
    base = project / "models/chinese-macbert-base"
    random.seed(2026)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    encoder = AutoModelForSequenceClassification.from_pretrained(base, local_files_only=True, num_labels=1)
    if args.split == "dev" and not args.load_trained:
        model = get_peft_model(
            encoder,
            LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["query", "value"],
                modules_to_save=["classifier"],
            ),
        ).cuda()
        train = read(src / "Text2DT_train.json")
        rng = random.Random(2026)
        pairs = [(r["text"], serialize(r["tree"]), corruptions(r)) for r in train]
        if any(not n for _, _, n in pairs):
            raise ValueError("Training row without contrasting tree")
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01
        )
        losses = []
        for epoch in range(3):
            model.train()
            rng.shuffle(pairs)
            batch_loss = []
            for start in range(0, len(pairs), 4):
                samples = pairs[start : start + 4]
                texts = []
                trees = []
                for text, positive, negatives in samples:
                    texts.extend([text] * 3)
                    trees.extend(
                        [positive, *rng.choices(negatives, k=2)]
                        if len(negatives) < 2
                        else [positive, *rng.sample(negatives, 2)]
                    )
                logits = values(model, tok, texts, trees).view(-1, 3)
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.zeros(len(samples), device="cuda", dtype=torch.long)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                batch_loss.append(float(loss.detach()))
            losses.append(float(np.mean(batch_loss)))
            print("epoch", epoch + 1, "loss", losses[-1], flush=True)
        model.save_pretrained(cp, safe_serialization=True)
        write_json(
            out / "verifier/training.json",
            {
                "train_rows": len(pairs),
                "distinct_negatives": sum(len(n) for _, _, n in pairs),
                "epochs": 3,
                "batch_size": 4,
                "seed": 2026,
                "loss": losses,
                "negative_count_per_step": 2,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            },
        )
        del model, encoder, optimizer
        torch.cuda.empty_cache()
        encoder = AutoModelForSequenceClassification.from_pretrained(
            base, local_files_only=True, num_labels=1
        )
    elif args.split == "test" and not read(out / "verifier/text2dt_metrics.json")["accepted"]:
        raise ValueError("Verifier did not pass development validation")
    model = PeftModel.from_pretrained(encoder, cp).cuda().eval()
    rows = read(src / f"Text2DT_{args.split}.json")
    raw = read(out / f"tree_{args.split}_nbest.json")
    old = (
        read(out / "tree_dev_baseline.json")
        if args.split == "dev"
        else deployed(project, "Text2DT_test.json")
    )
    candidates_by_rule = {"prior": [], "verifier_only": []}
    with torch.inference_mode():
        for row, hyp, prior in zip(rows, raw, old, strict=True):
            if row["text"] != hyp["text"] or row["text"] != prior["text"]:
                raise ValueError("Text misalignment")
            parsed = [decode("text2dt", row, a, prior) for a in hyp["completions"]]
            if parsed[0][0] != prior:
                raise ValueError("Baseline replay mismatch")
            candidates = [(rank, v) for rank, (v, valid) in enumerate(parsed) if valid]
            if not candidates:
                for outputs in candidates_by_rule.values():
                    outputs.append(prior)
                continue
            scores = values(
                model, tok, [row["text"]] * len(candidates), [serialize(v["tree"]) for _, v in candidates]
            ).tolist()
            # Fixed rank prior; a lower-ranked hypothesis needs positive verifier evidence.
            best = max(range(len(scores)), key=lambda j: scores[j] - 0.20 * candidates[j][0])
            candidates_by_rule["prior"].append(candidates[best][1])
            candidates_by_rule["verifier_only"].append(candidates[int(np.argmax(scores))][1])
    if args.split == "test":
        name = read(out / "verifier/text2dt_metrics.json")["chosen_rule"]
        pred = candidates_by_rule[name]
        write_json(out / "verifier/Text2DT_test.json", pred)
        write_json(
            out / "verifier/test_diagnostics.json",
            {"v16_test_reproduced": True, "changed": sum(a != b for a, b in zip(old, pred, strict=True))},
        )
        return
    parts = groups(rows)

    def score(answers):
        return {
            k: {
                n: v
                for n, v in evaluate(
                    "text2dt", [answers[i] for i in ix], [rows[i] for i in ix], data
                ).items()
                if n != "official_output"
            }
            for k, ix in parts.items()
        }

    ix = parts["select"]
    selection = {
        name: evaluate("text2dt", [ans[i] for i in ix], [rows[i] for i in ix], data)["tree_level_score"]
        for name, ans in candidates_by_rule.items()
    }
    selected = max(selection, key=selection.get)
    pred = candidates_by_rule[selected]
    a, b = score(old), score(pred)
    delta = {k: b[k]["tree_level_score"] - a[k]["tree_level_score"] for k in parts}
    accepted = (
        delta["all"] >= 0.005
        and min(delta["select"], delta["check"]) > 0
        and b["all"]["triplet_f1"] >= a["all"]["triplet_f1"] - 0.005
    )
    sys.path.insert(0, str((src / "evaluation").resolve()))
    from eval_func import eval as compare

    result = {
        "accepted": accepted,
        "baseline": a,
        "candidate": b,
        "delta": delta,
        "beam_rank_penalty": 0.20 if selected == "prior" else 0.0,
        "chosen_rule": selected,
        "selection_tree_scores": selection,
        "changed_development_trees": {
            k: sum(r != s for r, s in zip(v, old, strict=True)) for k, v in candidates_by_rule.items()
        },
        "confirmation_bootstrap": paired_check(
            old,
            pred,
            rows,
            parts["check"],
            expected=[a["check"]["tree_level_score"], b["check"]["tree_level_score"]],
            tree_compare=compare,
        ),
    }
    write_json(out / "verifier/text2dt_metrics.json", result)
    print(delta, accepted, flush=True)


if __name__ == "__main__":
    main()
