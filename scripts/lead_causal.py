"""Select a fusion rule per causal relation on half of dev, then verify on the other half."""

import argparse
import json
from pathlib import Path

from cblue_project.causal_linker import relation_key
from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode_all, evaluate, load_baselines
from lead_evaluation import WORK, baseline_file, halves, read


def fuse(lora, gplinker, policy):
    result = []
    for x, y in zip(lora, gplinker, strict=True):
        if x["text"] != y["text"]:
            raise ValueError("Mismatched relations and source text")
        chosen = {}
        for kind, mode in policy.items():
            left = {relation_key(v): v for v in x["relation_of_mention"] if v["relation"] == kind}
            right = {relation_key(v): v for v in y["relation_of_mention"] if v["relation"] == kind}
            if mode == "lora":
                group = left
            elif mode == "linker":
                group = right
            elif mode == "union":
                group = {**left, **right}
            elif mode == "agreement":
                group = {k: v for k, v in left.items() if k in right}
            else:
                raise ValueError(mode)
            chosen.update(group)
        result.append({"text": x["text"], "relation_of_mention": list(chosen.values())})
    return result


def same_relations(a, b):
    return len(a) == len(b) and all(
        x["text"] == y["text"]
        and {relation_key(v) for v in x["relation_of_mention"]}
        == {relation_key(v) for v in y["relation_of_mention"]}
        for x, y in zip(a, b)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    p = parser.parse_args().project
    data = p / "data/alltasks_20261030"
    src = data / "raw/CMedCausal"
    out = p / WORK
    root = p / "artifacts/iteration_20261118"
    dev = read(src / "CMedCausal_dev.json")
    original = read(root / "causal_hybrid/dev_predictions.json")
    lora = read(root / "causal_qwen/dev_predictions.json")
    linker, linker_test = load_baselines(p, "causal")
    prior = {1: "lora", 2: "lora", 3: "linker"}
    assert same_relations(fuse(lora, linker, prior), original)
    tune, hold = halves([x["text"] for x in dev])

    def stats(pred, which):
        m = evaluate("causal", [pred[i] for i in which], [dev[i] for i in which], data)
        return {
            "macro_f1": m["macro_f1"],
            "micro_f1": m["micro_f1"],
            "by_type": {k: v["micro_f1"] for k, v in m["per_relation"].items()},
        }

    options = ["lora", "linker", "union", "agreement"]
    trials = {mode: stats(fuse(lora, linker, {i: mode for i in prior}), tune) for mode in options}
    policy = {
        i: max(
            [prior[i]] + [m for m in options if m != prior[i]], key=lambda m: trials[m]["by_type"][str(i)]
        )
        for i in prior
    }
    merged = fuse(lora, linker, policy)
    subsets = {"tune": tune, "holdout": hold, "all": list(range(len(dev)))}
    before = {k: stats(original, v) for k, v in subsets.items()}
    after = {k: stats(merged, v) for k, v in subsets.items()}
    accepted = (
        after["all"]["macro_f1"] >= before["all"]["macro_f1"] + 0.005
        and after["holdout"]["macro_f1"] > before["holdout"]["macro_f1"]
        and all(after[k]["micro_f1"] >= before[k]["micro_f1"] - 0.005 for k in ["holdout", "all"])
    )
    result = {
        "tune_count": len(tune),
        "holdout_count": len(hold),
        "baseline": before,
        "candidate": after,
        "tune_rules": trials,
        "selected": policy,
        "accepted": accepted,
    }
    write_json(out / "causal_metrics.json", result)
    print(result, flush=True)
    if not accepted:
        return
    test = read(src / "CMedCausal_test.json")
    test_lora, diag = decode_all(
        "causal", test, read(root / "causal_hybrid/test_raw_predictions.json"), linker_test
    )
    if not same_relations(
        fuse(test_lora, linker_test, prior), json.loads(baseline_file(p, "CMedCausal_test.json"))
    ):
        raise ValueError("Replayed v14 test predictions differ")
    write_json(out / "CMedCausal_test.json", fuse(test_lora, linker_test, policy))


if __name__ == "__main__":
    main()
