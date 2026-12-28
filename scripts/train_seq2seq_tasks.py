"""Seq2seq fine-tuning for MedDG replies, Text2DT trees, and IMCS-V2-MRG reports."""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

from cblue_project.data import sha256, write_json
from cblue_project.seq2seq_model import fit_seq2seq

SAFE = {"[": "(", "]": ")", "|": "/", ",": "，", ";": "；", "\n": " "}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_official(source, name, attr=None):
    source = Path(source)
    if source.parent not in sys.path:
        sys.path.insert(0, str(source.parent.resolve()))
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, attr) if attr else module


def sanitize_field(text):
    for key, value in SAFE.items():
        text = text.replace(key, value)
    return text.strip()


# ---------------------------------------------------------------- MedDG

def meddg_pairs(dialogues, max_turns=12, max_chars=760):
    sources, targets = [], []
    for dialog in dialogues:
        history = []
        for turn in dialog:
            prefix = "医生：" if turn["id"] == "Doctor" else "患者："
            line = prefix + turn["Sentence"].strip()
            if turn["id"] == "Doctor" and history:
                sources.append("\n".join(history[-max_turns:])[-max_chars:])
                targets.append(turn["Sentence"].strip())
            history.append(line)
    return sources, targets


def fit_meddg(source, base, output, epochs=2, batch_size=24, accumulation_steps=2, learning_rate=2e-4, entity_augment=False):
    source, output = Path(source), Path(output)
    train = read_json(source / "MedDG_train.json")
    dev = read_json(source / "MedDG_dev.json")
    test = read_json(source / "MedDG_test.json")
    eval_module = load_official(source / "evaluate.py", "official_meddg_seq2seq")
    train_sources, train_targets = meddg_pairs(train)
    dev_sources = ["\n".join(r["history"])[-760:] for r in dev]
    dev_gold = [r["output"].strip() for r in dev]
    eval_module = load_official(source / "evaluate.py", "official_meddg_eval_aug")
    if entity_augment:
        def augment(source_text):
            hist = set()
            for surface, canonical in eval_module.entity_dict.items():
                if surface in source_text:
                    hist.add(canonical)
            listed = "、".join(sorted(hist)) if hist else "无明确症状"
            return f"症状：{listed}\n{source_text}"
        train_sources = [augment(s) for s in train_sources]
        dev_sources = [augment(s) for s in dev_sources]

    def metric(raw):
        f1, bleu = eval_module.clac_sentence_metric(list(dev_gold), [t.strip() for t in raw])
        return {"entity_f1": f1, "bleu_average": bleu, "average": (f1 + bleu) / 2}

    def writer(out, raw):
        records = []
        for row, text in zip(test, raw):
            records.append({"history": row["history"], "output": text.strip(), "id": row["id"]})
        write_json(out / "MedDG_test.json", records)

    test_sources = ["\n".join(r["history"])[-760:] for r in test]
    if entity_augment:
        def augment_any(source_text):
            hist = set()
            for surface, canonical in eval_module.entity_dict.items():
                if surface in source_text:
                    hist.add(canonical)
            listed = "、".join(sorted(hist)) if hist else "无明确症状"
            return f"症状：{listed}\n{source_text}"
        test_sources = [augment_any(s) for s in test_sources]
    return fit_seq2seq(train_sources, train_targets, dev_sources, base, output,
                       metric_fn=lambda raw: metric(raw)["average"], test_sources=test_sources,
                       test_writer=writer, model_purpose="meddg_reply",
                       epochs=epochs, batch_size=batch_size, accumulation_steps=accumulation_steps,
                       learning_rate=learning_rate,
                       max_source=448, max_target=96, num_beams=4, early_stop=2,
                       eval_batch_size=32, memory_fraction=.85,
                       data_audit={"data_origin": "authenticated_tianchi_download",
                                   "fit_split": "train",
                                   "train_sha256": sha256(source / "MedDG_train.json"),
                                   "dev_sha256": sha256(source / "MedDG_dev.json"),
                                   "test_sha256": sha256(source / "MedDG_test.json"),
                                   "train_dialogues": len(train), "train_pairs": len(train_sources),
                                   "test_labels_used": False})


# ---------------------------------------------------------------- Text2DT

def serialize_tree(tree):
    lines = []
    for node in tree:
        triples = ",".join("|".join(sanitize_field(str(part)) for part in triple)
                           for triple in node["triples"])
        lines.append(f"{node['role']}[{triples};{node['logical_rel']}]")
    return "\n".join(lines)


NODE_RE = re.compile(r"^([CD])\[(.*);(and|or|null)\]$")


def parse_tree(raw, fallback_tree):
    nodes = []
    for line in raw.strip().splitlines():
        match = NODE_RE.match(line.strip())
        if not match:
            continue
        role, body, logical = match.groups()
        triples = []
        if body:
            for chunk in body.split(","):
                parts = chunk.split("|")
                if len(parts) != 3 or not all(parts):
                    continue
                triples.append([parts[0], parts[1], parts[2]])
        nodes.append({"role": role, "triples": triples, "logical_rel": logical})
    return repair_tree(nodes) or copy.deepcopy(fallback_tree)


def repair_tree(nodes):
    """Enforce the official binary pre-order shape; unfilled slots become empty leaves."""
    slots, fixed = 1, []
    for node in nodes:
        if slots <= 0:
            break
        fixed.append({"role": node["role"], "triples": node["triples"],
                      "logical_rel": node["logical_rel"]})
        slots -= 1
        if node["role"] == "C":
            slots += 2
    while slots > 0:
        fixed.append({"role": "D", "triples": [], "logical_rel": "null"})
        slots -= 1
    return fixed


def fit_text2dt(source, base, output, epochs=12, batch_size=12, learning_rate=2e-4):
    source, output = Path(source), Path(output)
    train = read_json(source / "Text2DT_train.json")
    dev = read_json(source / "Text2DT_dev.json")
    test = read_json(source / "Text2DT_test.json")
    compute_score = load_official(source / "evaluation" / "Text2DT_eval.py", "official_text2dt").compute_score
    tree_counter = Counter()
    for record in train:
        tree_counter[serialize_tree(record["tree"])] += 1
    fallback_tree = parse_tree(tree_counter.most_common(1)[0][0], [{"role": "D", "triples": [], "logical_rel": "null"}])
    train_sources = [r["text"] for r in train]
    train_targets = [serialize_tree(r["tree"]) for r in train]

    def metric(raw):
        parsed = [{"text": row["text"], "tree": parse_tree(text, fallback_tree)}
                  for row, text in zip(dev, raw)]
        valid = sum(1 for row in parsed if row["tree"]) / len(parsed)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            try:
                compute_score(copy.deepcopy(dev), copy.deepcopy(parsed))
            except Exception as error:
                return {"tree_level_score": 0.0, "valid_ratio": valid, "error": str(error)}
        text = stream.getvalue()
        score = float(re.search(r"Final score \(tree level score\):\s+([\d.eE+-]+)", text).group(1))
        return {"tree_level_score": score, "valid_ratio": valid}

    def writer(out, raw):
        records = []
        for row, text in zip(test, raw):
            records.append({"text": row["text"], "tree": parse_tree(text, fallback_tree)})
        write_json(out / "Text2DT_test.json", records)

    return fit_seq2seq(train_sources, train_targets, [r["text"] for r in dev], base, output,
                       metric_fn=lambda raw: metric(raw)["tree_level_score"],
                       test_sources=[r["text"] for r in test], test_writer=writer,
                       model_purpose="text2dt_tree", epochs=epochs, batch_size=batch_size,
                       learning_rate=learning_rate, max_source=448, max_target=384,
                       num_beams=4, early_stop=4, label_smooth=0.0,
                       data_audit={"data_origin": "authenticated_tianchi_download",
                                   "fit_split": "train",
                                   "train_sha256": sha256(source / "Text2DT_train.json"),
                                   "dev_sha256": sha256(source / "Text2DT_dev.json"),
                                   "test_sha256": sha256(source / "Text2DT_test.json"),
                                   "train_count": len(train), "test_labels_used": False,
                                   "fallback": "train-most-common-tree"})


# ---------------------------------------------------------------- IMCS-V2-MRG

FIELDS = ("主诉", "现病史", "辅助检查", "既往史", "诊断", "建议")


def dialog_source(dialog, max_chars=1500):
    chief = dialog.get("self_report", dialog.get("self-report", ""))
    lines = [chief] + [turn["sentence"] for turn in dialog["dialogue"]]
    while len(lines) > 1 and sum(len(line) for line in lines) > max_chars:
        lines.pop(1)
    return "\n".join(lines)[:max_chars]


def report_target(report):
    return "".join(key + "：" + report[key] for key in FIELDS)


def parse_report(raw):
    report = {key: "" for key in FIELDS}
    matches = list(re.finditer("(?:" + "|".join(map(re.escape, FIELDS)) + ")[：:]", raw))
    for index, match in enumerate(matches):
        key = match.group(0)[:-1]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        report[key] = raw[match.end():end].strip()
    return report


def fit_mrg(source, base, output, epochs=5, batch_size=16, accumulation_steps=2, learning_rate=2e-4):
    source, output = Path(source), Path(output)
    train = read_json(source / "IMCS-V2_train.json")
    dev = read_json(source / "IMCS-V2_dev.json")
    test = read_json(source / "IMCS-V2_test.json")
    from rouge import Rouge
    scorer = Rouge()
    train_keys = sorted(train)
    dev_keys = sorted(dev)
    test_keys = sorted(test)
    train_sources = [dialog_source(train[key]) for key in train_keys]
    train_targets = [report_target(train[key]["report"][0]) for key in train_keys]
    dev_gold = [" ".join(report_target(dev[key]["report"][0])) for key in dev_keys]

    def metric(raw):
        texts = [" ".join(text) for text in raw]
        values = []
        for hypo, ref in zip(texts, dev_gold):
            try:
                score = scorer.get_scores(hypo, ref)[0]
                values.append([score[key]["f"] for key in ("rouge-1", "rouge-2", "rouge-l")])
            except ValueError:
                values.append([0.0, 0.0, 0.0])
        average = [sum(row) / 3 for row in values]
        return {"rouge_mean_f": float(sum(average) / len(average)), "count": len(average)}

    def writer(out, raw):
        reports = {}
        for key, text in zip(test_keys, raw):
            reports[key] = parse_report(text.strip())
        write_json(out / "IMCS-V2-MRG_test.json", reports)

    return fit_seq2seq(train_sources, train_targets, [dialog_source(dev[key]) for key in dev_keys],
                       base, output, metric_fn=lambda raw: metric(raw)["rouge_mean_f"],
                       test_sources=[dialog_source(test[key]) for key in test_keys],
                       test_writer=writer, model_purpose="imcs_mrg_report",
                       epochs=epochs, batch_size=batch_size, accumulation_steps=accumulation_steps,
                       learning_rate=learning_rate,
                       max_source=768, max_target=400, num_beams=4, early_stop=3,
                       eval_batch_size=16, memory_fraction=.8,
                       data_audit={"data_origin": "authenticated_tianchi_download",
                                   "fit_split": "train",
                                   "train_sha256": sha256(source / "IMCS-V2_train.json"),
                                   "dev_sha256": sha256(source / "IMCS-V2_dev.json"),
                                   "test_sha256": sha256(source / "IMCS-V2_test.json"),
                                   "train_dialogs": len(train_keys),
                                   "test_labels_used": False})


# ---------------------------------------------------------------- CHIP-CDEE

def normalize_tendency(value):
    value = (value or "").strip()
    return value if value in ("否定", "不确定") else ""


def serialize_events(events):
    lines = []
    for event in events:
        character = ",".join(sanitize_field(str(item)) for item in event["character"])
        anatomy = ",".join(sanitize_field(str(item)) for item in event["anatomy_list"])
        lines.append("|".join([sanitize_field(event["core_name"]), normalize_tendency(event["tendency"]),
                               character, anatomy]))
    return "\n".join(lines)


EVENT_RE = re.compile(r"^([^|\n]*)\|([^|\n]*)\|([^|\n]*)\|([^|\n]*)$")


def parse_events(raw):
    events = []
    for line in raw.strip().splitlines():
        match = EVENT_RE.match(line.strip())
        if not match:
            continue
        core, tendency, character, anatomy = (part.strip() for part in match.groups())
        if not core:
            continue
        events.append({"core_name": core, "tendency": normalize_tendency(tendency),
                       "character": [item for item in character.split(",") if item],
                       "anatomy_list": [item for item in anatomy.split(",") if item]})
    return events


def fit_cdee(source, base, output, epochs=8, batch_size=8, accumulation_steps=2, learning_rate=2e-4):
    source, output = Path(source), Path(output)
    train = read_json(source / "CHIP-CDEE_train.json")
    dev = read_json(source / "CHIP-CDEE_dev.json")
    test = read_json(source / "CHIP-CDEE_test.json")

    def event_key(event):
        return (event["core_name"], normalize_tendency(event["tendency"]),
                tuple(sorted(set(event["character"]))),
                tuple(sorted(set(event["anatomy_list"]))))

    def set_f1(pred_rows, gold_rows):
        tp = fp = fn = 0
        for pred, gold in zip(pred_rows, gold_rows):
            pred_set, gold_set = set(pred), set(gold)
            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
        precision = tp / (tp + fp) if tp + fp else 0.
        recall = tp / (tp + fn) if tp + fn else 0.
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        return {"precision": precision, "recall": recall, "f1": f1}

    def metric(raw):
        return set_f1([[event_key(event) for event in parse_events(text)] for text in raw],
                      [[event_key(event) for event in row["event"]] for row in dev])["f1"]

    def writer(out, raw):
        records = []
        for row, text in zip(test, raw):
            records.append({"id": row["id"], "text": row["text"], "event": parse_events(text)})
        write_json(out / "CHIP-CDEE_test.json", records)

    return fit_seq2seq([r["text"] for r in train], [serialize_events(r["event"]) for r in train],
                       [r["text"] for r in dev], base, output, metric_fn=metric,
                       test_sources=[r["text"] for r in test], test_writer=writer,
                       model_purpose="cdee_events", epochs=epochs, batch_size=batch_size,
                       accumulation_steps=accumulation_steps, learning_rate=learning_rate,
                       max_source=320, max_target=512, num_beams=4, early_stop=3,
                       eval_batch_size=24, label_smooth=0.0, memory_fraction=.8,
                       data_audit={"data_origin": "authenticated_tianchi_download",
                                   "fit_split": "train",
                                   "train_sha256": sha256(source / "CHIP-CDEE_train.json"),
                                   "dev_sha256": sha256(source / "CHIP-CDEE_dev.json"),
                                   "test_sha256": sha256(source / "CHIP-CDEE_test.json"),
                                   "train_count": len(train), "test_labels_used": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["meddg", "text2dt", "mrg", "cdee"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--accumulation-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0)
    parser.add_argument("--entity-augment", action="store_true")
    args = parser.parse_args()
    options = {key: getattr(args, key) for key in ("epochs", "batch_size", "accumulation_steps",
                                                   "learning_rate")
               if getattr(args, key)}
    if args.task == "meddg":
        fit_meddg(args.source, args.base, args.output, entity_augment=args.entity_augment, **options)
    elif args.task == "text2dt":
        fit_text2dt(args.source, args.base, args.output, **options)
    elif args.task == "cdee":
        fit_cdee(args.source, args.base, args.output, **options)
    else:
        fit_mrg(args.source, args.base, args.output, **options)


if __name__ == "__main__":
    main()
