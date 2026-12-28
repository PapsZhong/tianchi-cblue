"""Improve IMCS reports by retaining both ends of the encounter and training against both references."""

import argparse
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from cblue_project.data import sha256, write_json
from cblue_project.report_retrieval import FIELDS, score_report
from cblue_project.seq2seq_model import fit_seq2seq, generate
from refine_imcs_reports import combine, score_fields
from train_seq2seq_tasks import read_json, report_target
import joblib

SOURCE = Path("data/top10_official_20261030/mirror_imcs")
WORK = Path("artifacts/rank21_20261125")
REPORT = Path("artifacts/reports/rank21_20261125")
OLD = Path("artifacts/boost_20261102/mrg_t5")
BASE = Path("submissions/cblue3_v20_text2dt_20261120.zip")


def source(dialog):
    turns = [t["speaker"] + "：" + t["sentence"] for t in dialog["dialogue"]]
    text = " ".join(turns)
    if len(text) > 650:
        text = text[:340] + " …… " + text[-310:]
    return "自述：" + dialog["self_report"][:120] + " 对话：" + text


def load(split):
    return read_json(SOURCE / f"IMCS-V2_{split}.json")


def fit():
    train, dev = load("train"), load("dev")
    keys = sorted(dev, key=lambda k: hashlib.sha256(k.encode()).digest())[::2]
    # Only selection dialogues control checkpoint choice. The confirmation half remains unseen.
    judge = keys[::4]
    sources, targets = [], []
    for dialog in train.values():
        for ref in dialog["report"]:
            sources.append(source(dialog))
            targets.append(report_target(ref))

    def metric(raw):
        rows = combine(
            dict(zip(judge, raw, strict=True)),
            {k: dict.fromkeys(FIELDS, "") for k in judge},
            dict.fromkeys(FIELDS, "generate"),
        )
        return float(
            np.mean([score_report((rows[k], dev[k]["report"])) for k in judge])
        )

    fit_seq2seq(
        sources,
        targets,
        [source(dev[k]) for k in judge],
        OLD / "checkpoint",
        WORK / "mrg",
        metric_fn=metric,
        epochs=4,
        batch_size=3,
        accumulation_steps=6,
        learning_rate=6e-5,
        max_source=800,
        max_target=256,
        num_beams=3,
        eval_batch_size=12,
        memory_fraction=0.74,
        seed=2125,
        early_stop=4,
        label_smooth=0.04,
        model_purpose="imcs_two_reference",
        data_audit={
            "training_dialogues": len(train),
            "training_references": len(sources),
            "train_sha256": sha256(SOURCE / "IMCS-V2_train.json"),
            "checkpoint_selection_dialogues": len(judge),
        },
    )


def verify_saved_checkpoint():
    """Resume evaluation from the highest-scoring completed epoch after interruption."""
    directory = WORK / "mrg"
    history = read_json(directory / "history.json")
    best = max(history, key=lambda row: row["dev_metric"])
    metadata = read_json(directory / "metadata.json")
    if (
        metadata["epoch"] != best["epoch"]
        or metadata["selected_metric"] != best["dev_metric"]
    ):
        raise ValueError("Saved checkpoint and completed selection epochs disagree")
    dev = load("dev")
    ids = sorted(dev, key=lambda k: hashlib.sha256(k.encode()).digest())[::2][::4]
    checkpoint = directory / "checkpoint"
    net = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).cuda().eval()
    tok = AutoTokenizer.from_pretrained(checkpoint)
    restored = generate(net, tok, [source(dev[k]) for k in ids], "cuda", 256, 3, 12)
    if restored != read_json(directory / "dev_raw_predictions.json"):
        raise ValueError(
            "Cold checkpoint reload does not reproduce the stored selection outputs"
        )
    receipt = {
        "dev_predictions_identical": True,
        "dev_count": len(ids),
        "checkpoint_sha256": {
            "model.safetensors": sha256(checkpoint / "model.safetensors")
        },
    }
    write_json(directory / "restore_verification.json", receipt)
    write_json(
        REPORT / "mrg_fit.json",
        {
            "planned_epochs": 4,
            "completed_epochs": len(history),
            "selected_epoch": best["epoch"],
            "seed": 2125,
            "training_dialogues": 2472,
            "training_references": 4944,
            "train_sha256": sha256(SOURCE / "IMCS-V2_train.json"),
            "selection_checkpoint_replay": receipt,
            "history": history,
        },
    )


def compare(pred, gold, ids):
    with ProcessPoolExecutor(max_workers=5) as pool:
        values = list(
            pool.map(
                score_report, [(pred[k], gold[k]["report"]) for k in ids], chunksize=12
            )
        )
    return float(np.mean(values))


def predict(split):
    previous = read_json(Path("artifacts/reports/rank2_20261119/mrg_metrics.json"))
    if split == "test" and not read_json(REPORT / "mrg_metrics.json")["accepted"]:
        raise ValueError("Development check failed")
    dialogs = load(split)
    keys = sorted(dialogs)
    retriever = joblib.load("artifacts/top10_20261029/mrg_retrieval/retriever.joblib")
    mode = read_json(Path("artifacts/top10_20261029/mrg_retrieval/metadata.json"))[
        "mode"
    ]
    retrieved = retriever.predict(dialogs, mode)
    if split == "dev":
        old_raw = read_json(OLD / "dev_raw_predictions.json")
        old = combine(
            dict(zip(keys, old_raw, strict=True)), retrieved, previous["selected"]
        )
    else:
        import json

        with zipfile.ZipFile(BASE) as z:
            old = json.loads(z.read("IMCS-V2-MRG_test.json"))
    checkpoint = WORK / "mrg/checkpoint"
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).cuda().eval()
    tok = AutoTokenizer.from_pretrained(checkpoint)
    raw = generate(model, tok, [source(dialogs[k]) for k in keys], "cuda", 256, 3, 16)
    generated = combine(
        dict(zip(keys, raw, strict=True)), retrieved, dict.fromkeys(FIELDS, "generate")
    )
    order = sorted(keys, key=lambda k: hashlib.sha256(k.encode()).digest())
    if split == "dev":
        select, check = order[::2], order[1::2]
        field_scores = {
            f: {
                n: float(
                    score_fields(
                        [
                            (v[k][f], [ref[f] for ref in dialogs[k]["report"]])
                            for k in select
                        ]
                    )
                )
                for n, v in (("v20", old), ("new", generated))
            }
            for f in FIELDS
        }
        fields = [f for f in FIELDS if field_scores[f]["new"] > field_scores[f]["v20"]]
    else:
        fields = read_json(REPORT / "mrg_metrics.json")["new_fields"]
    result = {
        k: {f: (generated if f in fields else old)[k][f] for f in FIELDS} for k in keys
    }
    if split == "test":
        write_json(WORK / "IMCS-V2-MRG_test.json", result)
        return
    scores = {
        n: {
            g: compare(pred, dialogs, ids)
            for g, ids in (("select", select), ("check", check))
        }
        for n, pred in (("v20", old), ("new", result))
    }
    for s in scores.values():
        s["all"] = (s["select"] * len(select) + s["check"] * len(check)) / len(keys)
    if abs(scores["v20"]["all"] - previous["candidate"]["full"]) > 1e-8:
        raise ValueError("v20 development replay mismatch")
    gain = {g: scores["new"][g] - scores["v20"][g] for g in scores["new"]}
    record = dict(
        new_fields=fields,
        scores=scores,
        field_selection=field_scores,
        gain=gain,
        accepted=min(gain.values()) > 0 and gain["all"] >= 0.003,
    )
    write_json(REPORT / "mrg_metrics.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "verify", "dev", "test"])
    a = p.parse_args()
    if a.action == "fit":
        fit()
    elif a.action == "verify":
        verify_saved_checkpoint()
    else:
        predict(a.action)
