"""Run pinned upstream checkers; adapt missing raw labels in temporary copies only."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from cblue_project.data import sha256, split_path, write_json
from cblue_project.submission import BASELINE_TASKS, TIANCHI_TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--predictions", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--tasks", nargs="+", choices=TIANCHI_TASKS, default=BASELINE_TASKS)
args = parser.parse_args()
source_root, predictions = Path(args.data).resolve(), Path(args.predictions).resolve()
revision = "6a2c54f6a69265a33181c752a5350277149b8883"
results, checksums = [], {}
with tempfile.TemporaryDirectory() as temporary:
    temporary = Path(temporary)
    for filename in ["format_checker.py", *[f"format_checker_{t.upper()}.py" for t in args.tasks]]:
        url = f"https://raw.githubusercontent.com/CBLUEbenchmark/CBLUE/{revision}/format_checker/{filename}"
        payload = urllib.request.urlopen(url, timeout=30).read()
        (temporary / filename).write_bytes(payload)
        checksums[filename] = hashlib.sha256(payload).hexdigest()
    for task in args.tasks:
        raw = split_path(source_root, task, "test")
        prediction = predictions / raw.name
        if not raw.exists() or not prediction.exists():
            raise SystemExit(f"缺少已选择任务的原始测试文件或预测：{task}")
        rows = json.loads(raw.read_text(encoding="utf-8-sig"))
        missing = sum("label" not in r for r in rows)
        # Upstream load_file requires raw.label even though only raw IDs are compared.
        # Empty values here are placeholders, NOT test annotations.
        for row in rows:
            row.setdefault("label", "")
        compatible_raw = temporary / ("raw_" + raw.name)
        write_json(compatible_raw, rows)
        shutil.copyfile(prediction, temporary / prediction.name)
        command = [sys.executable, str(temporary / f"format_checker_{task.upper()}.py"),
                   compatible_raw.name, prediction.name]
        completed = subprocess.run(command, cwd=temporary, text=True, capture_output=True)
        results.append({
            "task": task, "exit_code": completed.returncode, "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(), "raw_sha256": sha256(raw),
            "prediction_sha256": sha256(prediction), "temporary_raw_sha256": sha256(compatible_raw),
            "raw_missing_label_count": missing,
            "adaptation": "仅在临时副本为缺失 label 补空字符串；保留全部原始 ID/文本/顺序，未改动原始文件或官方脚本。",
        })
        print(task, completed.returncode, completed.stdout.strip(), completed.stderr.strip())
if not results:
    raise SystemExit("没有同时找到测试文件和预测文件")
write_json(args.output, {
    "source": f"https://github.com/CBLUEbenchmark/CBLUE/tree/{revision}/format_checker",
    "checker_sha256": checksums, "checks": results,
    "compatibility_note": "直接使用无 label 的镜像测试文件会触发官方旧脚本 KeyError；使用记录的临时兼容副本完成检查。",
    "note": "仅检查格式；未提交天池，没有获得测试标签或测试分数。",
})
if any(r["exit_code"] for r in results):
    raise SystemExit(1)
