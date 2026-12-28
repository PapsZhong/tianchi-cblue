"""Reconstruct retrieval indices from locked train data after model restoration."""
import argparse
from pathlib import Path
import joblib

from cblue_project.expansion_data import read_json
from cblue_project.normalization import NormalizationRetriever,xlsx_terms
from cblue_project.report_retrieval import ReportRetriever

p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--models",type=Path,required=True)
a=p.parse_args()
for task in ("cdn_lexical","mrg_retrieval"):
    target=a.models/task/"retriever.joblib"
    if target.exists():
        print("Retained existing index:",task);continue
    if not (target.parent/"metadata.json").exists():raise ValueError("Restore model metadata first")
    if task=="cdn_lexical":
        source=a.data/"raw/CHIP-CDN"
        model=NormalizationRetriever(xlsx_terms(next(source.glob("*.xlsx"))),read_json(source/"CHIP-CDN_train.json"))
    else:model=ReportRetriever(read_json(a.data/"mirror_imcs/IMCS-V2_train.json"))
    joblib.dump(model,target)
    print("Rebuilt train-only index:",task,flush=True)
