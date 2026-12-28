"""Public PaddleNLP mirror, pinned to upstream metadata and checked before import."""
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .data import import_dataset, write_json
from .tasks import TASKS

UPSTREAM = "https://github.com/PaddlePaddle/PaddleNLP/blob/33fea90b160d02b3d97f4569b41aca4ba887aedb/paddlenlp/datasets/cblue.py"
# Archive and train/dev/test MD5s from pinned PaddleNLP BUILDER_CONFIGS.
CHECKSUMS = {
    "ctc": ("43d804211d46f9374c18ab13d6984f29", (
        "098ac22cafe7446393d941612f906531", "b48d52fd686bea286de1a3b123398483", "6a5f0f20f8f85f727d9ef1ea09f939d9")),
    "qic": ("7661e3a6b5daf4ee025ba407669788d8", (
        "fc7e359decfcf7b1316e7833acc97b8a", "2fd1f4131916239d89b213cc9860c1c6", "337dc7f3cdc77b1a21b534ecb3142a6b")),
    "qtr": ("a59686c2b489ac64ff6f0f029c1df068", (
        "7197f9ca963f337fc81ce6c8a1c97dc4", "e6c480aa46ef2dd04290afe165cdfa9a", "4ccfcf83eef0563b16914d5455d225a5")),
    "qqr": ("b7fdeed0ae56e450d7cf3aa7c0b19e20", (
        "f667e31610acf3f107369310b78d56a9", "597354382a806b8168a705584f4f6887", "2d257135c6e1651d24a84496dd50c658")),
    "sts": ("4d4db5ef14336e3179e4e1f3c1cc2621", (
        "c6150e2628f107cf2657feb4ed2ba65b", "2813ecc0222ef8e4612296776e54639d", "44394681097024aa922e4e33fa651360")),
}


def download_data(output, tasks=None):
    tasks = list(dict.fromkeys(tasks or TASKS))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"数据目录必须为空，避免覆盖：{output}")
    sources = []
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "splits"
        staging.mkdir()
        for key in tasks:
            task = TASKS[key]
            url = f"https://paddlenlp.bj.bcebos.com/datasets/cblue/{task.name}.zip"
            archive = Path(tmp) / f"{task.name}.zip"
            print(f"下载 {task.name}：{url}", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as handle:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > 128 * 1024 * 1024:
                            raise ValueError("镜像压缩包超过 128 MiB 限制")
                        handle.write(chunk)
            except OSError as exc:
                raise RuntimeError(f"下载失败；可改用 import-data 导入天池 ZIP：{exc}") from exc
            checksum = hashlib.md5(archive.read_bytes()).hexdigest()
            if checksum != CHECKSUMS[key][0]:
                raise ValueError(f"{task.name} 压缩包与固定版本校验值不一致，停止导入")
            with zipfile.ZipFile(archive) as handle:
                for split, expected in zip(("train", "dev", "test"), CHECKSUMS[key][1]):
                    filename = f"{task.name}_{split}.json"
                    members = [m for m in handle.infolist() if Path(m.filename).name == filename]
                    if len(members) != 1 or members[0].file_size > 128 * 1024 * 1024:
                        raise ValueError(f"缺失/重复/过大的 split：{filename}")
                    payload = handle.read(members[0])
                    if hashlib.md5(payload).hexdigest() != expected:
                        raise ValueError(f"{filename} 与上游校验值不一致")
                    (staging / filename).write_bytes(payload)
            sources.append({"task": key, "url": url, "archive_md5": checksum})
        manifest = import_dataset(staging, output)
    manifest.update({
        "data_origin": "paddlenlp_mirror_checksum_verified", "sources": sources,
        "source": "PaddleNLP public CBLUE mirror", "upstream_metadata": UPSTREAM,
        "note": "压缩包和划分文件均通过 PaddleNLP 固定版本 MD5；未声明与天池 177390 当前版本逐字节相同。"
                "数据使用条件以天池原始发布页为准，第三方代码许可不等于数据许可。",
    })
    write_json(output / "manifest.json", manifest)
    return manifest
