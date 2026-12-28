"""Lossless task adapters; context contains text only, never gold annotations."""
import json
from pathlib import Path

from .data import sha256, split_path, write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dialogue_rows(dialogues, require_labels=True, history_chars=200):
    rows = []
    for did, dialog in dialogues.items():
        history = [dialog.get("self_report", dialog.get("self-report", ""))]
        seen = set()
        for sentence in dialog["dialogue"]:
            sid = str(sentence["sentence_id"])
            if sid in seen:
                raise ValueError(f"Duplicate sentence ID: {did}/{sid}")
            seen.add(sid)
            text = sentence["sentence"]
            current = f'{sentence["speaker"]}：{text}'
            row = {"id": f"{did}/{sid}", "dialog_id": did, "sentence_id": sid,
                   "utterance": current, "context": "\n".join(history)[-history_chars:]}
            if require_labels:
                row["label"] = sentence["dialogue_act"]
            rows.append(row)
            history.append(current)
    return rows


def bio_spans(text, bio):
    """Return exclusive character boundaries. An orphan I starts a new span."""
    tags = bio.split() if isinstance(bio, str) else bio
    if len(tags) != len(text):
        raise ValueError(f"BIO/text length mismatch: {len(tags)} != {len(text)}")
    result, start, kind = [], None, None
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, label = tag.partition("-")
        if start is not None and (prefix != "I" or label != kind):
            result.append((start, i, kind))
            start, kind = None, None
        if prefix in ("B", "I") and start is None:
            start, kind = i, label
    return result


def sentence_symptoms(sentence):
    """Official priority for duplicate normalized symptoms: 1 > 0 > 2."""
    priority = {"2": 0, "0": 1, "1": 2}
    norms, types = sentence["symptom_norm"], sentence["symptom_type"]
    if len(norms) != len(types):
        raise ValueError("Symptom normalization/type length mismatch")
    result = {}
    for norm, state in zip(norms, types):
        if state not in priority:
            raise ValueError(f"Unknown symptom state: {state}")
        if norm and priority[state] > priority.get(result.get(norm), -1):
            result[norm] = state
    return result


def prepare_dac(source, output):
    source, output = Path(source), Path(output)
    manifest = {"data_origin": "hf_mirror_pending_official_comparison", "files": {},
                "adapter": "text-only speaker/current + preceding context tail 200 chars",
                "source_files": {}}
    for split in ("train", "dev", "test"):
        path = source / f"IMCS-V2_{split}.json"
        if not path.exists():
            if split == "test":
                continue
            raise FileNotFoundError(path)
        rows = dialogue_rows(read_json(path), split != "test")
        target = split_path(output, "dac", split)
        write_json(target, rows)
        manifest["files"][str(target.relative_to(output))] = sha256(target)
        manifest["source_files"][path.name] = {"sha256": sha256(path), "dialogue_count": len(read_json(path)),
                                               "sentence_count": len(rows)}
    write_json(output / "manifest.json", manifest)
    return manifest
