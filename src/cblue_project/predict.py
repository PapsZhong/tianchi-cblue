import json
from pathlib import Path

import numpy as np

from .data import load_records, write_json
from .tasks import get_task


class Predictor:
    def __init__(self, model_dir, device="auto"):
        self.directory = Path(model_dir)
        self.metadata = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        self.task_key = self.metadata["task"]
        self.task = get_task(self.task_key)
        if self.metadata["model_type"] == "tfidf_linear_svm":
            import joblib
            # joblib/pickle is executable: load only artifacts produced by trusted local runs.
            self.model = joblib.load(self.directory / "model.joblib")
        elif self.metadata["model_type"] == "transformer":
            from .neural import dependencies, select_device
            torch, AutoModel, AutoTokenizer, _ = dependencies()
            self.device = select_device(torch, device)
            self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "checkpoint")
            self.model = AutoModel.from_pretrained(self.directory / "checkpoint").to(self.device)
        elif self.metadata["model_type"] == "probability_ensemble":
            members = self.metadata["members"]
            weights = np.asarray([m["weight"] for m in members], dtype=float)
            if (len(members) < 2 or not np.isfinite(weights).all() or
                    (weights < 0).any() or weights.sum() <= 0):
                raise ValueError("集成至少需要两个成员及有限、非负且总和大于零的权重")
            self.weights = weights / weights.sum()
            self.members = []
            for member in members:
                directory = self.directory / member["path"]
                metadata = json.loads((directory / "metadata.json").read_text())
                if metadata["task"] != self.task_key or metadata["model_type"] != "transformer":
                    raise ValueError("集成成员必须为相同任务的 transformer 模型")
                if metadata["labels"] != list(self.task.labels):
                    raise ValueError("集成成员的标签顺序不一致")
                self.members.append(Predictor(directory, device))
        else:
            raise ValueError("未知模型类型")

    def predict(self, rows):
        if not rows:
            raise ValueError("至少提供一个样本")
        for row in rows:
            for field in self.task.fields:
                if not isinstance(row.get(field), str):
                    raise ValueError(f"{self.task.name} 需要字符串字段 {self.task.fields}")
            if not any(row[f].strip() for f in self.task.fields):
                raise ValueError("至少需要一个非空文本字段")
        if self.metadata["model_type"] == "tfidf_linear_svm":
            predictions = self.model.predict(rows).tolist()
            margins = np.asarray(self.model.decision_function(rows))
            if margins.ndim == 1:
                margins = np.column_stack((-margins, margins))
            classes = self.model.classes_
            scores = [{str(c): float(s) for c, s in zip(classes, row)} for row in margins]
        elif self.metadata["model_type"] == "probability_ensemble":
            probabilities = np.zeros((len(rows), len(self.task.labels)), dtype=float)
            for weight, member in zip(self.weights, self.members):
                member_scores = member.predict(rows)
                probabilities += weight * np.asarray([[r["scores"][label] for label in self.task.labels]
                                                      for r in member_scores])
            predictions = [self.task.labels[i] for i in probabilities.argmax(axis=1)]
            scores = [dict(zip(self.task.labels, p.tolist())) for p in probabilities]
        else:
            from .neural import predict_batches
            config = self.metadata["config"]
            predictions, probabilities = predict_batches(
                self.model, self.tokenizer, rows, self.task, config["max_length"],
                config["batch_size"], self.device,
            )
            scores = [dict(zip(self.task.labels, p)) for p in probabilities]
        return [{"label": p, "scores": s, "score_type": self.metadata["score_type"]}
                for p, s in zip(predictions, scores)]


def predict_file(model_dir, input_path, output_path, device="auto"):
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("输出文件不能覆盖输入数据")
    predictor = Predictor(model_dir, device)
    rows = load_records(input_path, predictor.task_key, require_labels=False)
    predictions = predictor.predict(rows)
    output = [dict(row, label=pred["label"]) for row, pred in zip(rows, predictions)]
    write_json(output_path, output)
    return {"count": len(output), "task": predictor.task_key, "output": str(output_path)}


def check_submission(raw_path, prediction_path, task_key):
    if Path(raw_path).resolve() == Path(prediction_path).resolve():
        raise ValueError("原始数据和预测文件不能相同")
    raw = load_records(raw_path, task_key, require_labels=False)
    predictions = load_records(prediction_path, task_key, require_labels=True)
    if len(raw) != len(predictions):
        raise ValueError("预测条数不一致")
    # Strict equality of every original field except label, including ID type and order.
    for source, pred in zip(raw, predictions):
        original = {k: v for k, v in source.items() if k != "label"}
        actual = {k: v for k, v in pred.items() if k != "label"}
        if original != actual:
            raise ValueError(f"id={source['id']} 原始字段、顺序或 id 类型发生变化")
        # Reader accepts historical QQR NA for training; submissions must use canonical labels.
    stored = json.loads(Path(prediction_path).read_text(encoding="utf-8-sig"))
    if any(not isinstance(row.get("label"), str) or row["label"] not in get_task(task_key).labels
           for row in stored):
        raise ValueError("提交标签必须为规范字符串，不接受 NA 或整数")
    return {"valid": True, "task": task_key, "count": len(raw),
            "note": "本地字段校验通过；最终以天池官方格式检查和评测为准。"}
