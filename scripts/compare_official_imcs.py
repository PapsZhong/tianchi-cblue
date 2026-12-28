"""Score frozen pre-migration checkpoints on current official dev gold.

Use saved development outputs when requested; otherwise recompute from released
weights. Validate old dev reproduction and model/input identity in either mode.
"""
import argparse
from pathlib import Path

import numpy as np
from transformers import AutoModelForSequenceClassification,AutoTokenizer

from cblue_project.data import sha256,write_json
from cblue_project.expansion_data import read_json,dialogue_rows
from cblue_project.span_model import load_span_rows,load_span_model,predict_spans,span_metrics
from cblue_project.symptom_model import (symptom_rows,predict_symptom_logits,symptom_predictions,
                                         merge_symptoms,map_f1)


def score_sr(dialogs,rows,logits,meta):
    local=symptom_predictions(logits,meta["norms"],meta["local_threshold"])
    global_local=symptom_predictions(logits,meta["norms"],meta["global_threshold"])
    glob=merge_symptoms(rows,global_local,logits,meta["norms"],meta["global_mode"])
    return {"utterance":map_f1([r["symptoms"] for r in rows],local),
            "dialogue":map_f1([d["implicit_info"]["Symptom"] for d in dialogs.values()],
                               [glob.get(did,{}) for did in dialogs])}


def compare(a):
    previous=a.previous_data/"mirror_imcs/IMCS-V2_dev.json"
    official=a.official_data/"mirror_imcs/IMCS-V2_dev.json"
    for directory,path in ((a.previous_data,previous),(a.official_data,official)):
        manifest=read_json(directory/"source_manifest.json")
        if sha256(path)!=manifest["files"]["mirror_imcs/IMCS-V2_dev.json"]["sha256"]:
            raise ValueError("Locked development source changed")
    old,current=read_json(previous),read_json(official)
    if dialogue_rows(old,False)!=dialogue_rows(current,False):raise ValueError("Text-only inputs differ")
    fingerprints={}
    for task,name in (("imcs_ner","imcs_ner_seed42"),("sr","symptom_seed42")):
        proof=read_json(a.previous_reports/(task+"_verification.json"))
        if not proof["dev_reload_verified"]:raise ValueError("Previous model not verified")
        if sha256(a.previous_data/"source_manifest.json")!=proof["source_manifest_sha256"]:
            raise ValueError("Previous source manifest differs from model verification")
        fingerprints[name]=proof["model_fingerprint"]
        for relative,expected in fingerprints[name].items():
            if sha256(a.models/name/relative)!=expected:raise ValueError("Previous model changed")
    directory=a.models/"imcs_ner_seed42";meta=read_json(directory/"metadata.json")
    old_rows=load_span_rows(previous,"imcs_ner");current_rows=load_span_rows(official,"imcs_ner")
    if a.use_cache:
        cache=directory/"dev_predictions.json"
        scored=[{(s,e,k):v for s,e,k,v in row} for row in read_json(cache)]
    else:
        model,tokenizer,_=load_span_model(directory,a.device)
        scored=predict_spans(model,tokenizer,old_rows,meta["max_length"],meta["labels"],meta["batch_size"],a.device)
        del model
    old_metric=span_metrics(old_rows,scored,meta["threshold"],True)
    if abs(old_metric["micro_f1"]-meta["best_dev_score"])>1e-10:raise ValueError("Old NER dev not reproduced")
    result={"evaluation_split":"current_official_dev","test_used_for_selection":False,
            "selection":"frozen previous checkpoints, thresholds and aggregation; identical text-only inputs",
            "used_saved_dev_cache":a.use_cache,"previous_dev_sha256":sha256(previous),
            "official_dev_sha256":sha256(official),
            "ner":{"model":"top10_20261029/imcs_ner_seed42",
                   "metric":span_metrics(current_rows,scored,meta["threshold"],True)}}
    directory=a.models/"symptom_seed42";meta=read_json(directory/"metadata.json")
    if a.use_cache:logits=np.load(directory/"dev_logits.npz")["logits"]
    else:
        model=AutoModelForSequenceClassification.from_pretrained(directory/"checkpoint").to(a.device)
        tokenizer=AutoTokenizer.from_pretrained(directory/"checkpoint")
        logits=predict_symptom_logits(model,tokenizer,symptom_rows(old),meta["max_length"],meta["batch_size"],a.device)
    old_metric=score_sr(old,symptom_rows(old),logits,meta)
    for level in ("utterance","dialogue"):
        if abs(old_metric[level]["micro_f1"]-meta[level]["micro_f1"])>1e-10:
            raise ValueError("Old SR dev not reproduced")
    result["sr"]={"model":"top10_20261029/symptom_seed42",**score_sr(current,symptom_rows(current),logits,meta)}
    result["old_dev_reproduced"]=True
    result["model_fingerprints"]=fingerprints
    if a.use_cache:result["cache_sha256"]={"ner":sha256(a.models/"imcs_ner_seed42/dev_predictions.json"),
                                          "sr":sha256(directory/"dev_logits.npz")}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("previous-data","official-data","models","previous-reports","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--use-cache",action="store_true")
    a=p.parse_args();result=compare(a);write_json(a.output,result)
    print({"ner":result["ner"]["metric"]["micro_f1"],"sr_utterance":result["sr"]["utterance"]["micro_f1"],
           "sr_dialogue":result["sr"]["dialogue"]["micro_f1"],"old_dev_reproduced":True})
