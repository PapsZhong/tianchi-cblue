"""Reuse unaffected dev-verified models after a locked official-data comparison."""
import argparse
import json
from pathlib import Path

from cblue_project.data import sha256, write_json
from cblue_project.expansion_data import read_json
from cblue_project.expanded_submission import validate_expansion, EXPANDED_TASKS


def reuse(previous_data, official_data, previous_predictions, previous_reports, migration, output):
    previous_data,official_data,previous_predictions,previous_reports,migration,output=map(
        Path,(previous_data,official_data,previous_predictions,previous_reports,migration,output))
    audit=read_json(migration)
    for directory,key in ((previous_data,"mirror_source_manifest_sha256"),
                          (official_data,"official_source_manifest_sha256")):
        manifest=directory/"source_manifest.json"
        if sha256(manifest)!=audit[key]:raise ValueError("Migration evidence/data mismatch")
        for name,row in read_json(manifest)["files"].items():
            if sha256(directory/name)!=row["sha256"]:raise ValueError("Locked data changed")
    if not all(row["training_view_semantically_identical"] for row in audit["cmeee"].values()):
        raise ValueError("CMeEE annotations changed")
    if not all(row["dac_inputs_and_gold_identical"] and row["mrg_inputs_and_gold_identical"]
               for row in audit["imcs"].values()):raise ValueError("DAC/MRG data changed")
    if not all(row["text_order_identical"] for row in audit["cdn"].values()) or not all(
            audit["cdn"][split]["gold_identical"] for split in ("train","dev")):
        raise ValueError("CDN data changed")
    output.mkdir(parents=True,exist_ok=True);results=[]
    for task in ("cmeee","cdn","dac","mrg"):
        name=EXPANDED_TASKS[task][0];source=previous_predictions/name
        evidence=read_json(previous_reports/(task+"_verification.json"))
        if not evidence.get("dev_reload_verified") or sha256(source)!=evidence["prediction_sha256"]:
            raise ValueError("Previous predictions differ from verified model export")
        payload=source.read_bytes()
        if task=="cmeee":
            if evidence["cmeee_end"]!="inclusive":raise ValueError("Unexpected old CMeEE convention")
            rows=json.loads(payload)
            for row in rows:
                for entity in row["entities"]:entity["end_idx"]+=1
            payload=(json.dumps(rows,ensure_ascii=False,indent=2)+"\n").encode()
        target=output/name
        if target.exists():
            if target.read_bytes()!=payload:raise ValueError("Existing export differs")
        else:target.write_bytes(payload)
        result=validate_expansion(task,target,official_data,"exclusive")
        result.update({"reuse_evidence":"official semantic equality of model inputs and train/dev gold",
                       "previous_verification_sha256":sha256(previous_reports/(task+"_verification.json")),
                       "dev_metrics":evidence["dev_metrics"],"previous_model":evidence["model"],
                       "old_prediction_sha256":sha256(source),"changed":"exclusive end +1" if task=="cmeee" else "none"})
        results.append(result)
    return {"migration_report_sha256":sha256(migration),"unchanged_dev_inputs_and_gold_verified":True,
            "unaffected_tasks":[r["task"] for r in results],"files":results}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("previous-data","official-data","previous-predictions","previous-reports","migration","output","report"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args();result=reuse(a.previous_data,a.official_data,a.previous_predictions,a.previous_reports,a.migration,a.output)
    write_json(a.report,result);print(json.dumps(result,ensure_ascii=False))
