"""Public implementation of the two-seed MacBERT probability average."""
import numpy as np

from cblue_project.predict import Predictor


def ensemble_scores(members, rows, device):
    if not members or not rows:
        raise ValueError("Expected at least one checkpoint and one input")
    task = None
    outputs = []
    for directory in members:
        predictor = Predictor(directory, device)
        if task is None:
            task = predictor.task
        if predictor.task != task or predictor.metadata["model_type"] != "transformer":
            raise ValueError("Expected transformer checkpoints for a single task")
        if tuple(predictor.metadata["labels"]) != task.labels:
            raise ValueError("Checkpoint label order differs from task labels")
        outputs.append([[r["scores"][label] for label in task.labels]
                        for r in predictor.predict(rows)])
        del predictor
    return task, np.mean(outputs, axis=0)
