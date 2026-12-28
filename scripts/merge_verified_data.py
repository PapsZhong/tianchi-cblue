"""Copy verified mirror splits into a new root without altering baseline data."""
import argparse
import json
from pathlib import Path
import shutil

from cblue_project.data import audit_dataset, sha256, write_json
from cblue_project.tasks import TASKS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", action="append", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
output = Path(args.output)
if output.exists() and any(output.iterdir()):
    parser.error("输出必须为空，保留原始数据和基线指纹")
files, sources, origins = {}, [], set()
for directory in map(Path, args.source):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("data_origin") != "paddlenlp_mirror_checksum_verified":
        raise ValueError("仅允许合并校验通过的公开镜像数据")
    origins.add(manifest["upstream_metadata"])
    sources.extend(manifest["sources"])
    for filename, digest in manifest["files"].items():
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".json":
            raise ValueError("数据清单包含非划分路径")
        source = directory / relative
        if sha256(source) != digest or filename in files:
            raise ValueError("数据指纹不符或合并文件重名")
        files[filename] = (source, digest)
if len(origins) != 1:
    raise ValueError("上游版本不一致")
for filename, (source, _) in files.items():
    destination = output / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
write_json(output / "manifest.json", {
    "data_origin": "paddlenlp_mirror_checksum_verified",
    "source": "PaddleNLP public CBLUE mirror", "upstream_metadata": next(iter(origins)),
    "sources": sources, "files": {name: digest for name, (_, digest) in files.items()},
    "reference_url": "https://tianchi.aliyun.com/dataset/177390",
    "note": "按既有清单逐文件复核并复制；原始基线数据未改动。未声明与天池当前版本逐字节相同。",
})
for task in dict.fromkeys(s["task"] for s in sources):
    audit = audit_dataset(output, task)
    assert audit["manifest_hashes_match"]
    print(task, {s: v["count"] for s, v in audit["splits"].items()})
