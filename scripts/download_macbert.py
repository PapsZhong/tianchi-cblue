"""Download official MacBERT files from a pinned revision and record SHA256s."""
import argparse
import json
import urllib.request
from pathlib import Path

from cblue_project.data import sha256, write_json

REPO = "hfl/chinese-macbert-base"
REVISION = "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"
WEIGHTS_SHA256 = "db0506d985574b80c33eec1cf13bd4c130585568753175871095ca13dbad9e23"
FILES = ["config.json", "pytorch_model.bin", "vocab.txt", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "README.md"]

parser = argparse.ArgumentParser()
parser.add_argument("--output", default="models/chinese-macbert-base")
parser.add_argument("--weights-url", help="可选权重下载镜像；内容必须与固定官方 SHA256 完全一致")
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
previous_path = output / "source_model.json"
previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
weight_transport = previous.get("weight_transport_url", "preexisting_local_checksum_verified")
for filename in FILES:
    destination = output / filename
    if destination.is_file():
        if filename == "pytorch_model.bin" and sha256(destination) != WEIGHTS_SHA256:
            raise ValueError("本地 MacBERT 权重与固定官方 SHA256 不一致")
        continue
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
    if filename == "pytorch_model.bin" and args.weights_url:
        url = args.weights_url
    if filename == "pytorch_model.bin":
        weight_transport = url
    temporary = output / (filename + ".part")
    print(f"Downloading {filename}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    if filename == "pytorch_model.bin" and sha256(temporary) != WEIGHTS_SHA256:
        raise ValueError("下载的权重未通过固定官方 SHA256 校验，停止导入")
    temporary.replace(destination)
manifest = {"repo_id": REPO, "revision": REVISION,
            "weight_transport_url": weight_transport,
            "official_weight_sha256": WEIGHTS_SHA256,
            "url": f"https://huggingface.co/{REPO}/tree/{REVISION}",
            "files": {name: sha256(output / name) for name in FILES}}
write_json(output / "source_model.json", manifest)
print(f"Saved pinned model and hashes: {output}", flush=True)
