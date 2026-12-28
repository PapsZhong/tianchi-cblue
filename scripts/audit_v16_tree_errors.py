"""Diagnose v16 dev errors and the availability of an exact tree in the frozen beam pool."""

import argparse
from collections import Counter
from pathlib import Path

from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode
from lead_evaluation import read
from refine_extraction import WORK, REPORT


def normalized(tree):
    # Match the official evaluator's node ordering, lowercasing, and triple sets.
    return tuple(
        (n["role"], n["logical_rel"], frozenset(tuple(s.lower() for s in t) for t in n["triples"]))
        for n in tree
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    project = parser.parse_args().project
    gold = read(project / "data/alltasks_20261030/raw/Text2DT/Text2DT_dev.json")
    old = read(project / WORK / "tree_dev_baseline.json")
    beams = read(project / WORK / "tree_dev_nbest.json")
    categories = Counter()
    in_beams = 0
    for label, base, pool in zip(gold, old, beams, strict=True):
        assert label["text"] == base["text"] == pool["text"]
        t, u = normalized(label["tree"]), normalized(base["tree"])
        if t == u:
            category = "exact"
        elif [a[0] for a in t] != [a[0] for a in u]:
            category = "different_topology"
        elif [a[2] for a in t] == [a[2] for a in u]:
            category = "connectives_only"
        else:
            category = "matching_topology_with_wrong_triples"
        categories[category] += 1
        parsed = [decode("text2dt", {"text": label["text"]}, c, base) for c in pool["completions"]]
        in_beams += any(ok and normalized(r["tree"]) == t for r, ok in parsed)
    official = read(project / "artifacts/reports/lead_tree_20261119/text2dt_metrics.json")["candidate"][
        "all"
    ]["tree_accuracy"]
    assert round(len(gold) * official) == categories["exact"]
    result = {
        "development_rows": len(gold),
        "v16_errors": dict(categories),
        "any_of_four_exact": in_beams,
        "additional_exact_trees_present": in_beams - categories["exact"],
        "no_exact_candidate": len(gold) - in_beams,
        "analysis_only": "Uses dev labels after model selection; not an achievable test score.",
    }
    write_json(project / REPORT / "tree_error_audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
