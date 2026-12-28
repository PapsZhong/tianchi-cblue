"""Strict official-format readers, dataset auditing, and traceable local import."""
import hashlib
import json
import shutil
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from .tasks import TASKS, get_task


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def load_records(path, task_key, require_labels=True):
    task = get_task(task_key)
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: 需要非空 JSON 数组")
    result, ids = [], set()
    for i, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: 第 {i + 1} 条不是对象")
        row = dict(item)
        if "id" not in row or isinstance(row["id"], (bool, dict, list)) or row["id"] is None:
            raise ValueError(f"{path}: 第 {i + 1} 条缺少有效 id")
        identity = str(row["id"])
        if not identity.strip() or identity in ids:
            raise ValueError(f"{path}: 空 id 或重复 id {identity!r}")
        ids.add(identity)
        for field in task.fields:
            if not isinstance(row.get(field), str):
                raise ValueError(f"{path}: id={identity} 缺少字符串字段 {field}")
        # Real QTR test data includes empty titles; preserve them and report in audit.
        if not any(row[f].strip() for f in task.fields):
            raise ValueError(f"{path}: id={identity} 至少需要一个非空字符串文本字段")
        if require_labels:
            label = str(row.get("label", ""))
            # Official QQR baseline folds NA into 0; never emit NA in predictions.
            if task_key.lower() == "qqr" and label == "NA":
                label = "0"
            if label not in task.labels:
                raise ValueError(f"{path}: id={identity} 的标签 {label!r} 不在 {task.labels}")
            row["label"] = label
        result.append(row)
    return result


def split_path(root, task_key, split):
    name = get_task(task_key).name
    return Path(root) / name / f"{name}_{split}.json"


def load_split(root, task_key, split, require_labels=None):
    return load_records(split_path(root, task_key, split), task_key,
                        split != "test" if require_labels is None else require_labels)


def text_key(row, task_key):
    return tuple(normalize(row[f]) for f in get_task(task_key).fields)


def audit_dataset(root, task_key):
    task = get_task(task_key)
    records, summary = {}, {}
    for split in ("train", "dev", "test"):
        path = split_path(root, task_key, split)
        if not path.is_file():
            if split != "test":
                raise FileNotFoundError(f"缺少 {path}")
            continue
        rows = load_split(root, task_key, split)
        records[split] = rows
        keys = [text_key(r, task_key) for r in rows]
        label_by_key = {}
        for row, key in zip(rows, keys):
            if split != "test":
                label_by_key.setdefault(key, set()).add(row["label"])
        lengths = sorted(sum(len(r[f]) for f in task.fields) for r in rows)
        summary[split] = {
            "count": len(rows), "sha256": sha256(path),
            "labels": dict(Counter(r["label"] for r in rows)) if split != "test" else None,
            "duplicate_text_rows": len(keys) - len(set(keys)),
            "empty_text_fields": {f: sum(not r[f].strip() for r in rows) for f in task.fields},
            "conflicting_label_texts": sum(len(v) > 1 for v in label_by_key.values()),
            "characters_p50": lengths[len(lengths) // 2],
            "characters_p95": lengths[min(len(lengths) - 1, int(len(lengths) * .95))],
            "characters_max": max(lengths),
        }
    overlaps = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if a in records and b in records:
            overlaps[f"{a}_{b}"] = len(
                {text_key(r, task_key) for r in records[a]} &
                {text_key(r, task_key) for r in records[b]}
            )
    manifest_path = Path(root) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    # A copied/stale manifest must not claim verified provenance for changed files.
    expected = manifest.get("files", {})
    matches = bool(expected) and all(
        expected.get(str(split_path(root, task_key, s).relative_to(root))) == stats["sha256"]
        for s, stats in summary.items()
    )
    origin = manifest.get("data_origin", "unverified_local") if matches else "unverified_local"
    return {
        "task": task_key, "data_origin": origin, "manifest_hashes_match": matches,
        "splits": summary, "text_overlap": overlaps,
        "missing_train_labels": sorted(set(task.labels) - {r["label"] for r in records["train"]}),
        "warnings": [f"{name} 存在 {n} 个相同文本；保留原始划分，评估时需披露"
                     for name, n in overlaps.items() if n],
    }


def import_dataset(source, output):
    """Copy only validated supported JSON splits; never extract arbitrary ZIP paths."""
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"导入目录必须为空，防止混合数据来源：{output}")
    expected = {f"{task.name}_{split}.json": (key, split)
                for key, task in TASKS.items() for split in ("train", "dev", "test")}
    payloads = {}
    max_bytes = 128 * 1024 * 1024
    if source.is_dir():
        for path in source.rglob("*.json"):
            if path.name in expected:
                if path.name in payloads:
                    raise ValueError(f"存在多个同名文件，请选择一个数据集版本：{path.name}")
                if path.stat().st_size > max_bytes:
                    raise ValueError(f"文件过大：{path}")
                payloads[path.name] = path.read_bytes()
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                name = Path(member.filename).name
                if name in expected and not member.is_dir():
                    if name in payloads or member.file_size > max_bytes:
                        raise ValueError(f"重复或过大的数据文件：{name}")
                    payloads[name] = archive.read(member)
    else:
        raise ValueError("source 应是官方数据解压目录或 ZIP 文件")
    if not payloads:
        raise ValueError("没有找到支持的官方命名文件（例如 KUAKE-QIC_train.json）")
    # Validate in staging before committing any output files.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for name, payload in payloads.items():
            key, split = expected[name]
            path = Path(tmp) / name
            path.write_bytes(payload)
            load_records(path, key, require_labels=split != "test")
        for name in payloads:
            key, split = expected[name]
            path = split_path(output, key, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(tmp) / name, path)
    manifest = {
        "data_origin": "user_provided_cblue_format",
        "source": str(source.resolve()),
        "reference_url": "https://tianchi.aliyun.com/dataset/177390",
        "note": "字段已校验；未验证本地文件与天池发布内容完全一致，数据许可仍以原始发布页为准。",
        "files": {str(split_path(output, *expected[n]).relative_to(output)):
                  sha256(split_path(output, *expected[n])) for n in sorted(payloads)},
    }
    write_json(output / "manifest.json", manifest)
    return manifest
