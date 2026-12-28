"""Validate one fixed node-level consensus across four structured decoders."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys

from cblue_project.data import write_json
from cblue_project.instruction_extraction import evaluate
from lead_evaluation import read
from refine_extraction import WORK, groups
from refine_uncertainty import paired_check


def vote_tree(trees):
    # The evaluated v16 tree gets two votes. The independent seed and the
    # two interpolated models each get one. Prefer v16 on an exact tie.
    weights = [2, 1, 1, 1]
    shapes = [tuple(n["role"] for n in t) for t in trees]
    votes = Counter()
    for shape, w in zip(shapes, weights, strict=True):
        votes[shape] += w
    shape = max(shapes, key=votes.get)
    members = [(t, w) for t, w, s in zip(trees, weights, shapes, strict=True) if s == shape]
    total = sum(w for _, w in members)
    merged = []
    for i, role in enumerate(shape):
        first = members[0][0][i]
        anchor = set(map(tuple, first["triples"]))
        counts = Counter()
        logic = Counter()
        for tree, w in members:
            node = tree[i]
            for triple in dict.fromkeys(map(tuple, node["triples"])):
                counts[triple] += w
            if len(node["triples"]) > 1:
                logic[node["logical_rel"]] += w
        triples = [list(k) for k, n in counts.items() if 2 * n > total or (2 * n == total and k in anchor)]
        if (role == "C" and not triples) or (len(triples) > 1 and not logic):
            merged.append(deepcopy(first))
        else:
            merged.append(
                {
                    "role": role,
                    "triples": triples,
                    "logical_rel": max(logic, key=logic.get) if len(triples) > 1 else "null",
                }
            )
    return merged


def vote_rows(sources):
    out = []
    for rows in zip(*sources, strict=True):
        text = rows[0]["text"]
        if any(r["text"] != text for r in rows):
            raise ValueError("Misaligned tree predictions")
        out.append({"text": text, "tree": vote_tree([r["tree"] for r in rows])})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    project = parser.parse_args().project
    out = project / WORK
    data = project / "data/alltasks_20261030"
    src = data / "raw/Text2DT"
    rows = read(src / "Text2DT_dev.json")
    old = read(out / "tree_dev_baseline.json")
    pred = vote_rows(
        [
            old,
            read(out / "tree_seed2026/dev_predictions.json"),
            read(out / "average_dev.json"),
            read(out / "quarter_dev.json"),
        ]
    )
    parts = groups(rows)

    def scores(answers):
        return {
            k: {
                m: v
                for m, v in evaluate(
                    "text2dt", [answers[i] for i in ix], [rows[i] for i in ix], data
                ).items()
                if m != "official_output"
            }
            for k, ix in parts.items()
        }

    a, b = scores(old), scores(pred)
    # A fixed confirmatory rule, with a larger minimum gain for this extra experiment.
    delta = {k: b[k]["tree_level_score"] - a[k]["tree_level_score"] for k in parts}
    passed = (
        delta["select"] >= 0.007
        and delta["check"] >= 0.003
        and delta["all"] >= 0.007
        and b["all"]["triplet_f1"] >= a["all"]["triplet_f1"] - 0.005
    )
    sys.path.insert(0, str((src / "evaluation").resolve()))
    from eval_func import eval as compare

    result = {
        "baseline": a,
        "candidate": b,
        "delta": delta,
        "accepted": passed,
        "weights": [2, 1, 1, 1],
        "confirmation_bootstrap": paired_check(
            old,
            pred,
            rows,
            parts["check"],
            expected=[a["check"]["tree_level_score"], b["check"]["tree_level_score"]],
            tree_compare=compare,
        ),
    }
    write_json(out / "tree_vote_metrics.json", result)
    print(delta, passed)


if __name__ == "__main__":
    main()
