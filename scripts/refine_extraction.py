"""Inputs and selection split for the November 20 v16 comparisons."""

import hashlib
import json
from pathlib import Path
import zipfile

from cblue_project.data import sha256

WORK = Path("artifacts/refine_20261120")
REPORT = Path("artifacts/reports/refine_20261120")
ARCHIVE = "cblue3_tree_v16_20261119.zip"
DIGEST = "a3933aab6c72271033aac519fb2b5b9d089494a9a1aefc1c9f9df027e557a5a4"


def deployed(project, name):
    path = project / "submissions" / ARCHIVE
    if sha256(path) != DIGEST:
        raise ValueError("Unexpected v16 submission archive")
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(name))


def groups(rows):
    texts = [row["text"] for row in rows]
    if len(set(texts)) != len(texts):
        raise ValueError("Duplicate development texts need a grouped split")
    order = sorted(range(len(texts)), key=lambda i: hashlib.sha256(("v17/" + texts[i]).encode()).digest())
    return {"select": order[::2], "check": order[1::2], "all": list(range(len(rows)))}
