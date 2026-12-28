"""Common development split and immutable reference for the v15 comparisons."""

import hashlib
import json
from pathlib import Path
import zipfile

BASE_NAME = "cblue3_v14_imcs_bge_20261119.zip"
BASE_SHA = "b1af47209ca0fcbc369e25ad63d6078ec78907878723d7e427eb0dcced621519"
REPORT = Path("artifacts/reports/lead_20261119")
WORK = Path("artifacts/lead_20261119")


def halves(texts):
    keys = [hashlib.sha256(text.encode()).digest() for text in texts]
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return order[::2], order[1::2]


def baseline_file(project, filename):
    path = project / "submissions" / BASE_NAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected v14 reference archive")
    with zipfile.ZipFile(path) as source:
        return source.read(filename)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
