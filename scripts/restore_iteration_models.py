"""Verify and restore model delta release parts into a project containing v1 models."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--parts", required=True, help="directory downloaded with gh release download")
parser.add_argument("--project", required=True, help="project directory containing artifacts/macbert from v1")
args = parser.parse_args()
folder, project = Path(args.parts), Path(args.project)
manifest = json.loads((folder / "iteration-models-manifest.json").read_text())
name = manifest["archive"]["filename"]
if not re.fullmatch(r"cblue_iteration_models_\d+\.zip", name):
    raise ValueError("模型包名称不合法")
parts = manifest["parts"]
if not parts or [p["filename"] for p in parts] != [f"{name}.part-{i:02d}" for i in range(len(parts))]:
    raise ValueError("分块缺失或顺序错误")
destination = folder / name
temporary = folder / (name + ".assembling")
combined = hashlib.sha256()
with temporary.open("wb") as output:
    for part in parts:
        digest, size = hashlib.sha256(), 0
        with (folder / part["filename"]).open("rb") as source:
            while chunk := source.read(8 * 1024 * 1024):
                digest.update(chunk)
                combined.update(chunk)
                output.write(chunk)
                size += len(chunk)
        if size != part["bytes"] or digest.hexdigest() != part["sha256"]:
            raise ValueError(f"分块校验失败：{part['filename']}")
if (temporary.stat().st_size != manifest["archive"]["bytes"] or
        combined.hexdigest() != manifest["archive"]["sha256"]):
    raise ValueError("合并后的模型包校验失败")
temporary.replace(destination)
with zipfile.ZipFile(destination) as archive:
    for item in archive.infolist():
        relative = Path(item.filename)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:2] != ("artifacts", "iteration_20261028"):
            raise ValueError("模型包包含非预期路径")
        existing = project / relative
        if existing.exists() and (not existing.is_file() or
                                 hashlib.sha256(existing.read_bytes()).digest() !=
                                 hashlib.sha256(archive.read(item)).digest()):
            raise ValueError(f"为保留本地模型，拒绝覆盖：{relative}")
    archive.extractall(project)
print(f"Verified and restored {name} into {project}")
