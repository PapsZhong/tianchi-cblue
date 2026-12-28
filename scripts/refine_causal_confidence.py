"""Augment v16 causal predictions with thresholded GPLinker evidence."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from cblue_project.causal_linker import decode, relation_key, score_edges
from cblue_project.data import write_json
from cblue_project.instruction_extraction import evaluate
from ensemble_causal import load
from lead_causal import same_relations
from lead_evaluation import read
from refine_extraction import WORK, deployed, groups
from refine_uncertainty import paired_check

# Thresholds for simple causal edges and for all three links of a condition.
POLICIES = {"strict": (1.0, 0.5), "balanced": (0.5, 0.0), "conditional_recall": (0.5, -0.75)}


def augment(baseline, scores, policy):
    simple, nested = [decode(baseline, scores, cutoff) for cutoff in POLICIES[policy]]
    results = []
    for row, causal, conditional in zip(baseline, simple, nested, strict=True):
        relations = {relation_key(r): r for r in row["relation_of_mention"]}
        for source, kind in [(causal, 1), (conditional, 2)]:
            for r in source["relation_of_mention"]:
                if r["relation"] == kind:
                    relations.setdefault(relation_key(r), r)
        results.append({"text": row["text"], "relation_of_mention": list(relations.values())})
    return results


def metrics(pred, gold):
    m = evaluate("causal", pred, gold, None)
    return {k: m[k] for k in ("macro_f1", "micro_f1")} | {
        "f1_by_type": {k: v["micro_f1"] for k, v in m["per_relation"].items()}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    project = parser.parse_args().project
    root = project / "data/alltasks_20261030/raw/CMedCausal"
    folder = project / WORK
    checkpoint = project / "artifacts/alltasks_20261030/causal_macbert/checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = load(checkpoint, "cuda")
    gold = read(root / "CMedCausal_dev.json")
    old = read(project / "artifacts/iteration_20261118/causal_hybrid/dev_predictions.json")
    if [r["text"] for r in old] != [r["text"] for r in gold]:
        raise ValueError("Development baseline text differs")

    def score(rows):
        return score_edges(
            model, tokenizer, [{"text": r["text"]} for r in rows], 384, 8, "cuda", floor=-1.0
        )

    scored = score(gold)
    replay = decode(old, scored, 0.0)
    if not same_relations(replay, read(checkpoint.parent / "dev_predictions.json")):
        raise ValueError("Could not reproduce the deployed linker")
    trials = {"v16": old, **{p: augment(old, scored, p) for p in POLICIES}}
    split = groups(gold)

    def evaluate_split(name, part):
        ids = split[part]
        return metrics([trials[name][i] for i in ids], [gold[i] for i in ids])

    select = {name: evaluate_split(name, "select") for name in trials}
    selected = max(select, key=lambda n: select[n]["macro_f1"])
    results = {
        name: {part: evaluate_split(name, part) for part in split}
        for name in dict.fromkeys(["v16", selected])
    }
    a, b = results["v16"], results[selected]
    accepted = (
        b["all"]["macro_f1"] >= a["all"]["macro_f1"] + 0.005
        and b["check"]["macro_f1"] > a["check"]["macro_f1"]
        and b["check"]["micro_f1"] >= a["check"]["micro_f1"]
        and b["all"]["micro_f1"] >= a["all"]["micro_f1"]
    )
    result = {
        "selection": select,
        "selected": selected,
        "scores": results,
        "accepted": accepted,
        "counts": {k: len(v) for k, v in split.items()},
        "thresholds": POLICIES,
        "baseline_linker_reproduced": True,
    }
    result["confirmation_bootstrap"] = paired_check(
        old,
        trials[selected],
        gold,
        split["check"],
        expected=[a["check"]["macro_f1"], b["check"]["macro_f1"]],
    )
    write_json(folder / "causal_metrics.json", result)
    print(result, flush=True)
    if accepted:
        test = deployed(project, "CMedCausal_test.json")
        test_scores = score(test)
        if not same_relations(
            decode(test, test_scores, 0.0), read(checkpoint.parent / "CMedCausal_test.json")
        ):
            raise ValueError("Test linker replay differs")
        write_json(folder / "CMedCausal_test.json", augment(test, test_scores, selected))


if __name__ == "__main__":
    main()
