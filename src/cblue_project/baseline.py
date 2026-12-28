import time
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import audit_dataset, load_split, write_json
from .evaluation import save_evaluation
from .features import MedicalTextFeatures
from .tasks import get_task


def train_baseline(data_root, task_key, output, c=1.0, ngram_max=3, interactions=True,
                   balanced=False, seed=42):
    task = get_task(task_key)
    output = Path(output)
    if (output / "metadata.json").exists():
        raise ValueError(f"已有模型，请使用新的输出目录保留实验记录：{output}")
    audit = audit_dataset(data_root, task_key)
    train, dev = load_split(data_root, task_key, "train"), load_split(data_root, task_key, "dev")
    labels = [r["label"] for r in train]
    if len(set(labels)) < 2:
        raise ValueError("训练集至少需要两个类别")
    pipeline = Pipeline([
        ("features", MedicalTextFeatures(task.fields, ngram_max=ngram_max, interactions=interactions)),
        ("classifier", LinearSVC(C=c, class_weight="balanced" if balanced else None,
                                  random_state=seed, dual="auto", max_iter=5000)),
    ])
    config = {"model_type": "tfidf_linear_svm", "C": c, "ngram_max": ngram_max,
              "interactions": interactions, "balanced": balanced, "seed": seed,
              "max_features": 80000}
    start = time.perf_counter()
    pipeline.fit(train, labels)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predictions = pipeline.predict(dev).tolist()
    predict_seconds = time.perf_counter() - start
    metrics = save_evaluation(output, dev, predictions, task_key, audit, config, labels,
                              train_seconds, predict_seconds)
    joblib.dump(pipeline, output / "model.joblib")
    write_json(output / "metadata.json", {
        "task": task_key, "model_type": "tfidf_linear_svm", "config": config,
        "data_origin": audit["data_origin"], "labels": list(task.labels),
        "score_type": "svm_margin_not_probability",
    })
    return metrics
