"""Select one decoder on the frozen selection split and evaluate it once on the confirmation split."""

import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys

from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import evaluate, valid_tree
from lead_evaluation import read
from refine_extraction import groups
from refine_uncertainty import paired_check
from tree20_codec import BASE, BASE_SHA, REPORT, SOURCE, WORK, original

NAMES = ("nested4", "facts4", "nested14", "native14")
POLICIES = ("whole_consensus", "node_consensus", "fact_consensus")
DATA = Path("data/alltasks_20261030")


def topology(tree):
    return tuple(n["role"] for n in tree)


def triples(node):
    return frozenset(tuple(t) for t in node["triples"])


def similarity(a, b):
    left, right = triples(a), triples(b)
    return (2 * len(left & right) + int(a["logical_rel"] == b["logical_rel"]) + 1) / (
        len(left) + len(right) + 2
    )


def combine(trees, policy, compare):
    if policy == "whole_consensus":
        utilities = [0.0] * len(trees)
        for i, j in combinations(range(len(trees)), 2):
            if trees[i] == trees[j]:
                s = 1.0
            else:
                v = compare(deepcopy(trees[i]), deepcopy(trees[j]))
                maximum = v[3] + v[4] + 2 * (v[10] + v[11])
                s = 0.5 * (1 - v[8] / max(1, maximum) + 2 * (v[5] + 1e-6) / (v[6] + v[7] + 2e-6))
            utilities[i] += s
            utilities[j] += s
        return trees[max(range(len(trees)), key=utilities.__getitem__)]
    shape = Counter(topology(t) for t in trees).most_common(1)[0][0]
    aligned = [t for t in trees if topology(t) == shape]
    result = []
    for nodes in zip(*aligned, strict=True):
        anchor = max(nodes, key=lambda n: sum(similarity(n, other) for other in nodes))
        if policy == "node_consensus":
            result.append(anchor)
            continue
        if policy != "fact_consensus":
            raise ValueError(policy)
        counts = Counter()
        for n in nodes:
            counts.update(dict.fromkeys(map(tuple, n["triples"]), 1))
        majority = [
            t
            for t, n in counts.items()
            if 2 * n > len(nodes) or (2 * n == len(nodes) and t in triples(anchor))
        ]
        if not majority and anchor["role"] == "C":
            result.append(anchor)
            continue
        logic_votes = Counter(n["logical_rel"] for n in nodes if n["logical_rel"] != "null")
        if len(majority) > 1 and not logic_votes:
            result.append(anchor)
            continue
        result.append(
            {
                "role": anchor["role"],
                "triples": [list(t) for t in majority],
                "logical_rel": logic_votes.most_common(1)[0][0] if len(majority) > 1 else "null",
            }
        )
    if not valid_tree(result):
        raise ValueError("Consensus yielded invalid topology")
    return result


def predictions(split, names, policies):
    baseline = original(split)
    sources = {"v19": baseline}
    for name in names:
        rows = read(WORK / name / f"{split}.json")
        if [r["text"] for r in rows] != [r["text"] for r in baseline]:
            raise ValueError("Misaligned texts")
        sources[name] = rows
    sys.path.insert(0, str((SOURCE / "evaluation").resolve()))
    from eval_func import eval as compare

    result = dict(sources)
    for policy in policies:
        result[policy] = [
            {
                "text": r["text"],
                "tree": combine([rows[i]["tree"] for rows in sources.values()], policy, compare),
            }
            for i, r in enumerate(baseline)
        ]
    return result, compare


def validation():
    if sha256(BASE) != BASE_SHA:
        raise ValueError("Unexpected reference ZIP")
    gold = read(SOURCE / "Text2DT_dev.json")
    split = groups(gold)
    rows, compare = predictions("dev", NAMES, POLICIES)
    diagnostics = {n: read(WORK / n / "dev_decode.json") for n in NAMES}

    def score(pred, ids):
        result = evaluate("text2dt", [pred[i] for i in ids], [gold[i] for i in ids], DATA)
        return {k: v for k, v in result.items() if k != "official_output"}

    table = {k: score(rs, split["select"]) for k, rs in rows.items()}

    def eligible(name):
        members = NAMES if name in POLICIES else (name,) if name != "v19" else ()
        return all(diagnostics[m]["parsed"] / diagnostics[m]["trees"] >= 0.95 for m in members)

    winner = max((k for k in table if eligible(k)), key=lambda k: table[k]["tree_level_score"])
    summary = {
        k: {g: score(rows[k], ids) for g, ids in split.items()} for k in dict.fromkeys(("v19", winner))
    }
    a, b = summary["v19"], summary[winner]
    if abs(a["all"]["tree_level_score"] - 0.6853021062997853) > 1e-8:
        raise ValueError("v19 development replay mismatch")
    gain = {g: b[g]["tree_level_score"] - a[g]["tree_level_score"] for g in split}
    accepted = (
        gain["all"] >= 0.005
        and min(gain["select"], gain["check"]) > 0
        and b["all"]["triplet_f1"] >= a["all"]["triplet_f1"] - 0.002
    )
    record = {
        "dataset": "Text2DT",
        "base_version": 19,
        "base_job_id": 50361,
        "base_submission_sha256": BASE_SHA,
        "selected": winner,
        "accepted": accepted,
        "selection_scores": table,
        "official_scores": summary,
        "tree_score_gain": gain,
        "decode_diagnostics": diagnostics,
        "split_counts": {k: len(v) for k, v in split.items()},
        "confirmation_bootstrap": paired_check(
            rows["v19"],
            rows[winner],
            gold,
            split["check"],
            expected=[a["check"]["tree_level_score"], b["check"]["tree_level_score"]],
            tree_compare=compare,
        ),
    }
    components = {}
    exact_matches = {}
    for name in dict.fromkeys(("v19", winner)):
        stats = [
            compare(deepcopy(row["tree"]), deepcopy(truth["tree"]))
            for row, truth in zip(rows[name], gold, strict=True)
        ]
        totals = [sum(v[j] for v in stats) for j in range(12)]
        exact_matches[name] = [bool(v[1]) for v in stats]
        components[name] = {
            "exact_trees": int(totals[1]),
            "topology_matches": sum(
                topology(r["tree"]) == topology(t["tree"]) for r, t in zip(rows[name], gold, strict=True)
            ),
            "path_f1": 2 * (totals[5] + 1e-6) / (totals[6] + totals[7] + 2e-6),
            "normalized_edit_distance": totals[8] / (totals[3] + totals[4] + 2 * (totals[10] + totals[11])),
        }
        if abs(totals[1] / totals[0] - summary[name]["all"]["tree_accuracy"]) > 1e-6:
            raise ValueError("Exact tree count does not match the official scorer")
        reconstructed = (1 - components[name]["normalized_edit_distance"] + components[name]["path_f1"]) / 2
        if abs(reconstructed - summary[name]["all"]["tree_level_score"]) > 1e-8:
            raise ValueError("Decision path and edit components do not match the official score")
    record["components_all"] = components
    baseline_exact = exact_matches["v19"]
    candidate_exact = exact_matches[winner]
    record["exact_tree_changes"] = {
        "corrected": sum(new and not old for old, new in zip(baseline_exact, candidate_exact, strict=True)),
        "lost": sum(old and not new for old, new in zip(baseline_exact, candidate_exact, strict=True)),
        "retained": sum(old and new for old, new in zip(baseline_exact, candidate_exact, strict=True)),
    }
    write_json(REPORT / "validation.json", record)
    print(winner, gain, accepted, flush=True)


def export():
    rec = read(REPORT / "validation.json")
    if not rec["accepted"]:
        raise ValueError("Development gate failed")
    winner = rec["selected"]
    members = NAMES if winner in POLICIES else (winner,)
    for n in members:
        diag = read(WORK / n / "test_decode.json")
        if diag["parsed"] / diag["trees"] < 0.95:
            raise ValueError("Test parse coverage below minimum")
    rows, _ = predictions("test", members, (winner,) if winner in POLICIES else ())
    result = rows[winner]
    if not all(valid_tree(r["tree"]) for r in result):
        raise ValueError("Invalid output")
    write_json(WORK / "Text2DT_test.json", result)
    write_json(
        REPORT / "test_export.json",
        {
            "trees": len(result),
            "changed_trees": sum(a["tree"] != b["tree"] for a, b in zip(result, rows["v19"], strict=True)),
            "deployed_members": list(members),
            "prediction_sha256": sha256(WORK / "Text2DT_test.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["dev", "test"])
    if p.parse_args().action == "dev":
        validation()
    else:
        export()
