"""Rerank valid decision trees using two independently fine-tuned LoRA adapters."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from peft import PeftModel
from transformers import AutoTokenizer

from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode_all, evaluate, target
from lead_evaluation import read
from refine_extraction import WORK, deployed, groups
from refine_uncertainty import paired_check
from refine_tree_adapter_average import average_trees
from refine_tree_ranking import generate as beam_variants, refine, train_logic
from train_instruction_extractor import inputs, load_model, generate as greedy


@torch.inference_mode()
def tree_likelihoods(model, tokenizer, rows, pools):
    scores = []
    for row, candidates in zip(rows, pools, strict=True):
        prefix = inputs(tokenizer, "text2dt", {"text": row["text"]})
        answers = [
            tokenizer.encode(target("text2dt", tree), add_special_tokens=False) + [tokenizer.eos_token_id]
            for tree in candidates
        ]
        values = []
        # Limit memory on long trees by scoring two targets at a time.
        for start in range(0, len(answers), 2):
            pair = answers[start : start + 2]
            width = max(map(len, pair))
            ids = torch.tensor(
                [prefix + a + [tokenizer.pad_token_id] * (width - len(a)) for a in pair], device="cuda"
            )
            mask = torch.tensor(
                [[1] * (len(prefix) + len(a)) + [0] * (width - len(a)) for a in pair], device="cuda"
            )
            logits = model(
                input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=width + 1
            ).logits[:, :-1]
            for i, a in enumerate(pair):
                loss = cross_entropy(logits[i, : len(a)].float(), torch.tensor(a, device="cuda"))
                values.append(-float(loss))
        scores.append(np.array(values))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    project = args.project
    out = project / WORK
    final = out / "final"
    data = project / "data/alltasks_20261030"
    src = data / "raw/Text2DT"
    src_first = project / "artifacts/iteration_20261118/text2dt_qwen"
    src_second = out / "tree_seed2026"
    first_trial = read(out / "text2dt_metrics.json")
    first_method = first_trial["selected"]
    if args.split == "test":
        decision = read(final / "text2dt_metrics.json")
        if not decision["accepted"]:
            raise ValueError("No validated tree replacement")
    rows = read(src / f"Text2DT_{args.split}.json")
    if args.split == "test" and decision["selected"] in ("average_adapters", "quarter_adapter"):
        reference = deployed(project, "Text2DT_test.json")
        pred, diag = average_trees(
            project, rows, reference, 0.5 if decision["selected"] == "average_adapters" else 0.25
        )
        if diag["raw_parse_success_rate"] < 0.95:
            raise ValueError("Unexpected decrease in test parse success")
        write_json(final / "Text2DT_test.json", pred)
        write_json(
            final / "test_diagnostics.json",
            {"generation": diag, "changed": sum(x != y for x, y in zip(pred, reference, strict=True))},
        )
        return
    beams = read(out / f"tree_{args.split}_nbest.json")
    fallback = (
        read(src_first / "dev_predictions.json")
        if args.split == "dev"
        else deployed(project, "Text2DT_test.json")
    )
    sys.path.insert(0, str((src / "evaluation").resolve()))
    from eval_func import eval as compare

    clf, _ = train_logic(read(src / "Text2DT_train.json"))
    variants = beam_variants(rows, beams, fallback, clf, compare)
    baseline = variants["v16"]
    if args.split == "test" and baseline != fallback:
        raise ValueError("Top beam differs from the submitted v16 trees")
    if args.split == "test" and decision["selected"] == "first_stage":
        rows_out = variants[first_method]
        write_json(final / "Text2DT_test.json", rows_out)
        write_json(
            final / "test_diagnostics.json",
            {
                "v16_test_reproduced": True,
                "changed": sum(x != y for x, y in zip(rows_out, baseline, strict=True)),
            },
        )
        return
    base = project / "models/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)

    def load(directory):
        return PeftModel.from_pretrained(load_model(base), directory / "checkpoint").eval()

    model = load(src_second)
    if args.split == "dev" and (src_second / "dev_raw_predictions.json").exists():
        raw = read(src_second / "dev_raw_predictions.json")
    else:
        raw = greedy(model, tok, "text2dt", [{"text": r["text"]} for r in rows], 4, 1024)
    second, diag = decode_all("text2dt", rows, raw, baseline)
    pools = []
    for i, (record, row) in enumerate(zip(beams, rows, strict=True)):
        variants_i, _ = decode_all("text2dt", [row] * 4, record["completions"], [baseline[i]] * 4)
        unique = []
        for tree in [*variants_i, second[i], variants[first_method][i]]:
            if tree not in unique:
                unique.append(tree)
        pools.append(unique)
    newer = tree_likelihoods(model, tok, rows, pools)
    del model
    torch.cuda.empty_cache()
    original = load(src_first)
    older = tree_likelihoods(original, tok, rows, pools)
    picked = [pool[int(np.argmax(a + b))] for pool, a, b in zip(pools, older, newer, strict=True)]
    corrected = [{"text": r["text"], "tree": refine(r["tree"], r["text"], clf)} for r in picked]
    trials = {
        "v16": baseline,
        "first_stage": variants[first_method],
        "seed2026": second,
        "two_seed_rerank": picked,
        "two_seed_rerank_ground_logic": corrected,
    }
    if args.split == "test":
        write_json(final / "Text2DT_test.json", trials[decision["selected"]])
        write_json(
            final / "test_diagnostics.json",
            {
                "seed2026": diag,
                "v16_test_reproduced": True,
                "changed": sum(x != y for x, y in zip(trials[decision["selected"]], baseline, strict=True)),
            },
        )
        return
    parts = groups(rows)

    def metrics(name, part):
        ix = parts[part]
        m = evaluate("text2dt", [trials[name][i] for i in ix], [rows[i] for i in ix], data)
        return {k: v for k, v in m.items() if k != "official_output"}

    adapter_diagnostics = {}
    for name, prefix in [("average_adapters", "average"), ("quarter_adapter", "quarter")]:
        diag_mix = read(out / f"{prefix}_dev_diagnostics.json")
        adapter_diagnostics[name] = diag_mix
        if diag_mix["raw_parse_success_rate"] >= 0.95:
            mix = read(out / f"{prefix}_dev.json")
            if [r["text"] for r in mix] != [r["text"] for r in rows]:
                raise ValueError("Misaligned interpolated-adapter predictions")
            trials[name] = mix
    select = {k: metrics(k, "select") for k in trials}
    selected = max(select, key=lambda k: select[k]["tree_level_score"])

    def table(name):
        return {s: metrics(name, s) for s in parts}

    scores = {n: table(n) for n in dict.fromkeys(["v16", selected])}
    a, b = scores["v16"], scores[selected]
    accepted = (
        b["all"]["tree_level_score"] >= a["all"]["tree_level_score"] + 0.003
        and b["check"]["tree_level_score"] > a["check"]["tree_level_score"]
        and b["all"]["triplet_f1"] >= a["all"]["triplet_f1"] - 0.005
    )
    # If the second stage fails, the separately validated first stage is eligible.
    choice = selected
    if not accepted and first_trial["accepted"]:
        choice = "first_stage"
        accepted = True
        scores[choice] = table(choice)
    result = {
        "scores": scores,
        "selection": select,
        "selection_winner": selected,
        "selected": choice,
        "accepted": accepted,
        "first_stage_method": first_method,
        "seed2026_parse": diag,
        "adapter_parse": adapter_diagnostics,
        "counts": {k: len(v) for k, v in parts.items()},
        "candidate_mean_count": float(np.mean([len(p) for p in pools])),
    }
    result["confirmation_bootstrap"] = paired_check(
        baseline,
        trials[choice],
        rows,
        parts["check"],
        expected=[a["check"]["tree_level_score"], scores[choice]["check"]["tree_level_score"]],
        tree_compare=compare,
    )
    write_json(final / "text2dt_metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
