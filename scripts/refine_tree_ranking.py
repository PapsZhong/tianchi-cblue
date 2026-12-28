"""Compare source-grounded beam consensus and train-only connective prediction."""

import argparse
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode, evaluate
from export_text2dt_best import snap
from lead_evaluation import read
from refine_extraction import WORK, deployed, groups


def logic_features(text, node):
    """Describe the language joining mentions in a multi-triple node."""
    triples = node["triples"]
    objects = set(t[2] for t in triples)
    mentions = objects if len(objects) > 1 else {t[0] for t in triples}
    spans = sorted((text.index(m), text.index(m) + len(m)) for m in mentions if m and m in text)
    role = node["role"]
    features = {
        "role": role,
        "relations": ",".join(sorted({t[1] for t in triples})),
        "count": str(min(5, len(triples))),
        "role_count": role + str(min(5, len(triples))),
    }
    contexts = []
    if spans:
        start, end = spans[0][0], spans[-1][1]
        contexts += [("left", text[max(0, start - 8) : start]), ("right", text[end : end + 6])]
    for (_, prev), (nxt, _) in zip(spans, spans[1:]):
        if prev <= nxt:
            gap = text[prev:nxt]
            contexts.append(("between", gap if len(gap) <= 16 else gap[:8] + gap[-8:]))
    for key, part in contexts:
        for width in (1, 2, 3):
            for i in range(len(part) - width + 1):
                gram = key + ":" + part[i : i + width]
                features[gram] = 1
                features[role + ":" + gram] = 1
    return features


def train_logic(train):
    features, labels = [], []
    for row in train:
        for n in row["tree"]:
            if len(n["triples"]) > 1 and n["logical_rel"] in ("and", "or"):
                features.append(logic_features(row["text"], n))
                labels.append(n["logical_rel"])
    clf = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000, C=0.5))
    clf.fit(features, labels)
    return clf, len(labels)


@lru_cache(maxsize=10000)
def grounded(mention, text):
    return snap(mention, text, min_ratio=0.80) or mention


def refine(tree, text, clf=None):
    nodes = deepcopy(tree)
    for n in nodes:
        triples = []
        for subject, relation, obj in n["triples"]:
            triple = [grounded(subject, text), relation, grounded(obj, text)]
            if triple not in triples:
                triples.append(triple)
        n["triples"] = triples
        if len(triples) <= 1:
            n["logical_rel"] = "null"
        elif clf is not None:
            proba = clf.predict_proba([logic_features(text, n)])[0]
            if max(proba) >= 0.80:
                n["logical_rel"] = str(clf.classes_[np.argmax(proba)])
    return nodes


def consensus(trees, text, compare):
    # Use the official tree-edit and decision-path components on pairs of
    # model hypotheses. Only source text and model hypotheses enter the vote.
    weight = (4, 3, 2, 1)[: len(trees)]
    utility = np.eye(len(trees))
    for i in range(len(trees)):
        for j in range(i):
            if trees[i] == trees[j]:
                u = 1.0
            else:
                v = compare(deepcopy(trees[i]), deepcopy(trees[j]))
                denom = v[3] + v[4] + 2 * (v[10] + v[11])
                path = 2 * v[5] / max(1, v[6] + v[7])
                u = 0.5 * (1 - v[8] / max(1, denom) + path)
            utility[i, j] = utility[j, i] = u
    scores = utility @ np.array(weight) / sum(weight)

    def unsupported(tree):
        return sum(s not in text or o not in text for n in tree for s, _, o in n["triples"])

    return trees[max(range(len(trees)), key=lambda i: (scores[i] - 0.05 * unsupported(trees[i]), -i))]


def generate(rows, beams, fallback, clf, compare):
    variants = {k: [] for k in ("v16", "ground", "consensus", "ground_logic", "consensus_ground_logic")}
    for raw, row, old in zip(beams, rows, fallback, strict=True):
        text = row["text"]
        if text != raw["text"] or text != old["text"] or len(raw["completions"]) != 4:
            raise ValueError("Unexpected beam or input alignment")
        decoded = [decode("text2dt", {"text": text}, completion, old) for completion in raw["completions"]]
        top = decoded[0][0]["tree"]
        trees = [r["tree"] for r, valid in decoded if valid]
        best = consensus(trees, text, compare) if trees else top
        options = [top, refine(top, text), best, refine(top, text, clf), refine(best, text, clf)]
        for key, tree in zip(variants, options, strict=True):
            variants[key].append({"text": text, "tree": tree})
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    project = args.project
    out = project / WORK
    data = project / "data/alltasks_20261030"
    src = data / "raw/Text2DT"
    sys.path.insert(0, str((src / "evaluation").resolve()))
    from eval_func import eval as compare

    clf, count = train_logic(read(src / "Text2DT_train.json"))
    rows = read(src / f"Text2DT_{args.split}.json")
    baseline = (
        read(project / "artifacts/iteration_20261118/text2dt_qwen/dev_predictions.json")
        if args.split == "dev"
        else deployed(project, "Text2DT_test.json")
    )
    beams = read(out / f"tree_{args.split}_nbest.json")
    options = generate(rows, beams, baseline, clf, compare)
    if args.split == "test":
        m = read(out / "text2dt_metrics.json")
        if not m["accepted"] or options["v16"] != baseline:
            raise ValueError("Development gate failed or v16 test replay differs")
        write_json(out / "Text2DT_test.json", options[m["selected"]])
        return
    splits = groups(rows)

    def score(name, subset):
        ix = splits[subset]
        values = evaluate("text2dt", [options[name][i] for i in ix], [rows[i] for i in ix], data)
        return {k: v for k, v in values.items() if k != "official_output"}

    select = {k: score(k, "select") for k in options}
    chosen = max(select, key=lambda k: select[k]["tree_level_score"])
    scores = {k: {s: score(k, s) for s in splits} for k in dict.fromkeys(["v16", chosen])}
    a, b = scores["v16"], scores[chosen]
    historical = read(project / "artifacts/reports/lead_tree_20261119/text2dt_metrics.json")["candidate"][
        "all"
    ]
    if any(abs(a["all"][k] - historical[k]) > 1e-8 for k in historical):
        raise ValueError(f"v16 beam replay differs: {a['all']} vs {historical}")
    accepted = (
        b["all"]["tree_level_score"] >= a["all"]["tree_level_score"] + 0.003
        and b["check"]["tree_level_score"] > a["check"]["tree_level_score"]
        and b["all"]["triplet_f1"] >= a["all"]["triplet_f1"] - 0.005
    )
    result = {
        "selected": chosen,
        "selection": select,
        "scores": scores,
        "accepted": accepted,
        "counts": {k: len(v) for k, v in splits.items()},
        "training_connectives": count,
        "v16_development_reproduced": True,
    }
    write_json(out / "text2dt_metrics.json", result)
    write_json(out / "tree_dev_baseline.json", options["v16"])
    print(result, flush=True)


if __name__ == "__main__":
    main()
