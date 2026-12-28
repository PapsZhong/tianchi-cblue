"""Validation for the generative CHIP-CDN prediction file."""
import subprocess
import sys
from pathlib import Path

import json

from cblue_project.data import sha256


def validate_cdn_generative(source, prediction):
    source, prediction = Path(source), Path(prediction)
    raw = json.loads(source.read_text(encoding="utf-8-sig"))
    rows = json.loads(prediction.read_text(encoding="utf-8-sig"))
    if len(rows) != len(raw):
        raise ValueError("CDN prediction count mismatch")
    for index, (x, y) in enumerate(zip(raw, rows)):
        if x["text"] != y.get("text"):
            raise ValueError(f"CDN source text/order changed at {index}")
        terms = [t for t in y.get("normalized_result", "").split("##") if t]
        if not terms:
            raise ValueError(f"CDN empty normalized_result at {index}")
        if len(terms) != len(set(terms)):
            raise ValueError(f"CDN duplicate terms at {index}")
    checkers = Path("data/top10_official_20261030/official_checkers")
    proc = subprocess.run([sys.executable, str((checkers / "format_checker_CDN.py").resolve()),
                           str(source.resolve()), prediction.name],
                          cwd=prediction.parent.resolve(), capture_output=True, text=True, timeout=120)
    if proc.returncode or "Format Check Success!" not in proc.stdout:
        raise ValueError("CDN official checker failed: " + proc.stdout[-300:] + proc.stderr[-300:])
    return {"task": "cdn", "filename": prediction.name, "count": len(rows),
            "source_sha256": sha256(source), "prediction_sha256": sha256(prediction),
            "official_checker_passed": True}
