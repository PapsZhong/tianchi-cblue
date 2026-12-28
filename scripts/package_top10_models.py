"""Create a model delta, fingerprint every file, and split into verified parts."""
import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile
import re

from cblue_project.data import sha256,write_json
from cblue_project.expansion_data import read_json

MODELS=("cmeee_converted_seed42","imcs_ner_seed42","dac_accuracy_seed42","symptom_seed42",
        "cdn_rerank_seed42","cdn_lexical","mrg_retrieval","mdc_tfidf_svm")
METADATA=("metadata.json","metrics.json","training_config.json","history.json","data_audit.json")

p=argparse.ArgumentParser()
for name in ("models","verification-reports","output"):p.add_argument("--"+name,type=Path,required=True)
p.add_argument("--tasks",nargs="+",choices=["cmeee","imcs_ner","dac","sr","cdn","mrg","mdc"],
               default=["cmeee","imcs_ner","dac","sr","cdn","mrg"])
p.add_argument("--iteration",default="top10_20261029")
p.add_argument("--archive-name",default="cblue_top10_models_20261029.zip")
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
if not re.fullmatch(r"top10_(?:official_)?[0-9]{8}",a.iteration):raise ValueError("Invalid iteration")
if Path(a.archive_name).name!=a.archive_name or not a.archive_name.endswith(".zip"):raise ValueError("Invalid archive name")
reports=[read_json(a.verification_reports/(k+"_verification.json")) for k in a.tasks]
if any(r.get("dev_reload_verified") is not True for r in reports):raise ValueError("Missing successful reload verification")
for report in reports:
    if report["task"]=="mdc":
        if sha256(a.models/"mdc_tfidf_svm/model.joblib")!=report["model_sha256"]:
            raise ValueError("Clinical-finding model changed since verification")
        continue
    fingerprints=(report["model_fingerprint"] if report["task"]!="cdn" else None)
    targets=([(report["model"],fingerprints)] if fingerprints is not None else
             [("cdn_lexical",report["model_fingerprint"]["lexical"]),
              ("cdn_rerank_seed42",report["model_fingerprint"]["neural"])])
    for name,expected in targets:
        for relative,value in expected.items():
            if sha256(a.models/name/relative)!=value:raise ValueError("Model differs from its dev verification")
task_models={"cmeee":["cmeee_converted_seed42"],"imcs_ner":["imcs_ner_seed42"],
             "dac":["dac_accuracy_seed42"],"sr":["symptom_seed42"],
             "cdn":["cdn_rerank_seed42","cdn_lexical"],"mrg":["mrg_retrieval"],"mdc":["mdc_tfidf_svm"]}
selected={n for task in a.tasks for n in task_models[task]}
files=[]
for name in MODELS:
    if name not in selected:continue
    directory=a.models/name
    for path in [*[directory/n for n in METADATA],directory/"model.joblib",*sorted((directory/"checkpoint").glob("*"))]:
        if path.is_file():
            relative=Path("cblue_project/artifacts")/a.iteration/name/path.relative_to(directory)
            files.append({"source":path,"path":str(relative),"bytes":path.stat().st_size,"sha256":sha256(path)})
archive=a.output/a.archive_name
if archive.exists():raise ValueError("Use a new output directory")
with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for row in files:
        info=zipfile.ZipInfo(row["path"],date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o100644<<16
        with z.open(info,"w",force_zip64=True) as target,row["source"].open("rb") as source:
            shutil.copyfileobj(source,target,2*1024*1024)
        if sha256(row["source"])!=row["sha256"]:raise ValueError("Model changed while packaging")
parts=[];size=100*1024*1024
with archive.open("rb") as source:
    index=1
    while chunk:=source.read(size):
        part=archive.with_name(archive.name+f".part-{index:03d}");part.write_bytes(chunk)
        parts.append({"filename":part.name,"bytes":len(chunk),"sha256":sha256(part)});index+=1
digest=hashlib.sha256()
for row in parts:
    with (a.output/row["filename"]).open("rb") as source:
        while block:=source.read(2*1024*1024):digest.update(block)
if digest.hexdigest()!=sha256(archive):raise ValueError("Reassembled parts mismatch")
manifest={"format_version":1,"kind":"top10_iteration_model_delta","iteration":a.iteration,"archive":archive.name,
          "archive_bytes":archive.stat().st_size,"archive_sha256":sha256(archive),"parts":parts,
          "files":[{k:v for k,v in row.items() if k!="source"} for row in files],
          "retrieval_index_rebuild":"scripts/rebuild_expansion_indices.py",
          "note":f"{sum((a.models/n/'checkpoint').is_dir() for n in selected)} trained MacBERT checkpoints; {sum((a.models/n/'model.joblib').is_file() for n in selected)} trained SVM checkpoint(s). Retrieval indices, if needed, are reconstructed locally from locked training data.",
          "online_status":"not_submitted","goal_achieved":False}
write_json(a.output/"top10-models-manifest.json",manifest)
print({"archive_bytes":manifest["archive_bytes"],"sha256":manifest["archive_sha256"],"parts":len(parts),"files":len(files)},flush=True)
