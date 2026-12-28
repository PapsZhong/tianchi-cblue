"""Reload selected models, reproduce dev results, then export unlabeled test files."""
import argparse
import gc
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cblue_project.data import load_split, sha256, write_json
from cblue_project.evaluation import compute_metrics
from cblue_project.expanded_submission import EXPANDED_TASKS, validate_expansion
from cblue_project.expansion_data import dialogue_rows, read_json
from cblue_project.normalization import decode_terms, term_metrics
from cblue_project.predict import Predictor
from cblue_project.span_model import (load_span_model, load_span_rows, predict_spans,
                                      span_metrics, flat_spans)
from cblue_project.symptom_model import (symptom_rows, predict_symptom_logits, select_symptoms,
                                         symptom_predictions, merge_symptoms)


def fingerprint(directory):
    directory=Path(directory)
    names=[directory/"metadata.json",*sorted((directory/"checkpoint").glob("*"))]
    if (directory/"retriever.joblib").exists():names.append(directory/"retriever.joblib")
    return {str(p.relative_to(directory)):sha256(p) for p in names if p.is_file()}


def equal_metric(actual,expected):
    if abs(float(actual)-float(expected))>1e-10:
        raise ValueError(f"Reloaded dev metric mismatch: {actual} != {expected}")


def export_span(a,task):
    name="cmeee_converted_seed42" if task=="cmeee" else "imcs_ner_seed42"
    directory=a.models/name;before=fingerprint(directory)
    model,tokenizer,meta=load_span_model(directory,a.device)
    prefix="converted_cmeee/CMeEE-V2" if task=="cmeee" else "mirror_imcs/IMCS-V2"
    dev=load_span_rows(a.data/(prefix+"_dev.json"),task)
    audit=read_json(directory/"data_audit.json")
    if sha256(a.data/(prefix+"_dev.json"))!=audit["dev_sha256"]:raise ValueError("Dev source changed")
    scored=predict_spans(model,tokenizer,dev,meta["max_length"],meta["labels"],meta["batch_size"],a.device)
    metrics=span_metrics(dev,scored,meta["threshold"],task=="imcs_ner")
    equal_metric(metrics["micro_f1"],meta["best_dev_score"])
    test_path=a.data/("mirror_cmeee/CMeEE-V2_test.json" if task=="cmeee" else "mirror_imcs/IMCS-V2_test.json")
    test=load_span_rows(test_path,task,False)
    results=predict_spans(model,tokenizer,test,meta["max_length"],meta["labels"],meta["batch_size"],a.device)
    if task=="cmeee":
        output=[]
        for row,candidates in zip(test,results):
            entities=[{"start_idx":s,"end_idx":e-1 if a.cmeee_end=="inclusive" else e,
                       "type":k,"entity":row["text"][s:e]}
                      for (s,e,k),score in sorted(candidates.items()) if score>meta["threshold"]]
            output.append({"text":row["text"],"entities":entities})
    else:
        output={did:{} for did in read_json(test_path)}
        for row,candidates in zip(test,results):
            tags=["O"]*len(row["text"])
            spans=flat_spans({k:v for k,v in candidates.items() if v>meta["threshold"]})
            for s,e,kind in spans:
                tags[s]="B-"+kind
                for i in range(s+1,e):tags[i]="I-"+kind
            did,sid=row["id"].split("/",1);output[did][sid]=" ".join(tags)
    write_json(a.predictions/EXPANDED_TASKS[task][0],output)
    if before!=fingerprint(directory):raise ValueError("Model changed during verification/export")
    return {"model":name,"model_fingerprint":before,"dev_metrics":metrics,"best_epoch":meta["best_epoch"]}


def export_dac(a):
    directory=a.models/"dac_accuracy_seed42";before=fingerprint(directory)
    predictor=Predictor(directory,a.device)
    dev=load_split(a.data/"flat_dac","dac","dev")
    audit=read_json(directory/"data_audit.json")
    source=a.data/"flat_dac/IMCS-V2-DAC-flat/IMCS-V2-DAC-flat_dev.json"
    if sha256(source)!=audit["splits"]["dev"]["sha256"]:raise ValueError("DAC dev source changed")
    predictions=predictor.predict(dev);metrics=compute_metrics(dev,[p["label"] for p in predictions],"dac")
    equal_metric(metrics["accuracy"],read_json(directory/"metrics.json")["accuracy"])
    dialogs=read_json(a.data/"mirror_imcs/IMCS-V2_test.json");rows=dialogue_rows(dialogs,False)
    predictions=predictor.predict(rows);output={did:{} for did in dialogs}
    for row,pred in zip(rows,predictions):output[row["dialog_id"]][row["sentence_id"]]=pred["label"]
    write_json(a.predictions/EXPANDED_TASKS["dac"][0],output)
    if before!=fingerprint(directory):raise ValueError("Model changed during export")
    return {"model":directory.name,"model_fingerprint":before,
            "dev_metrics":{k:metrics[k] for k in ("accuracy","macro_f1")},
            "best_epoch":predictor.metadata["config"]["best_epoch"]}


def export_sr(a):
    directory=a.models/"symptom_seed42";before=fingerprint(directory);meta=read_json(directory/"metadata.json")
    model=AutoModelForSequenceClassification.from_pretrained(directory/"checkpoint").to(a.device)
    tokenizer=AutoTokenizer.from_pretrained(directory/"checkpoint")
    dialogs=read_json(a.data/"mirror_imcs/IMCS-V2_dev.json");dev=symptom_rows(dialogs)
    if sha256(a.data/"mirror_imcs/IMCS-V2_dev.json")!=read_json(directory/"data_audit.json")["dev_sha256"]:
        raise ValueError("SR dev source changed")
    logits=predict_symptom_logits(model,tokenizer,dev,meta["max_length"],meta["batch_size"],a.device)
    selected=select_symptoms(dev,dialogs,logits,meta["norms"])
    for level in ("utterance","dialogue"):equal_metric(selected[level]["micro_f1"],meta[level]["micro_f1"])
    if any(selected[k]!=meta[k] for k in ("local_threshold","global_threshold","global_mode")):
        raise ValueError("SR dev selection changed on reload")
    dialogs=read_json(a.data/"mirror_imcs/IMCS-V2_test.json");rows=symptom_rows(dialogs,False)
    logits=predict_symptom_logits(model,tokenizer,rows,meta["max_length"],meta["batch_size"],a.device)
    local=symptom_predictions(logits,meta["norms"],meta["local_threshold"])
    global_local=symptom_predictions(logits,meta["norms"],meta["global_threshold"])
    glob=merge_symptoms(rows,global_local,logits,meta["norms"],meta["global_mode"])
    output={did:{"global":glob.get(did,{})} for did in dialogs}
    for row,pred in zip(rows,local):output[row["dialog_id"]][row["sentence_id"]]=pred
    write_json(a.predictions/EXPANDED_TASKS["sr"][0],output)
    if before!=fingerprint(directory):raise ValueError("Model changed during export")
    return {"model":directory.name,"model_fingerprint":before,"dev_metrics":selected,"best_epoch":meta["best_epoch"]}


def rerank_decode(candidates,probabilities,threshold):
    result=[];offset=0
    for cands in candidates:
        scores=probabilities[offset:offset+len(cands)];offset+=len(cands)
        order=sorted(range(len(cands)),key=lambda i:(-scores[i],i))
        result.append([cands[i][0] for i in order[:3] if i==order[0] or scores[i]>threshold])
    if offset!=len(probabilities):raise ValueError("Reranker score count mismatch")
    return result


def rerank_scores(predictor,rows,candidates):
    pairs=[{"text":row["text"],"candidate":term} for row,cands in zip(rows,candidates) for term,s in cands]
    return [r["scores"]["1"] for r in predictor.predict(pairs)]


def export_cdn(a):
    lexical=a.models/"cdn_lexical";neural=a.models/"cdn_rerank_seed42"
    before={"lexical":fingerprint(lexical),"neural":fingerprint(neural)}
    model=joblib.load(lexical/"retriever.joblib");meta=read_json(lexical/"metadata.json")
    predictor=Predictor(neural,a.device)
    dev=read_json(a.data/"raw/CHIP-CDN/CHIP-CDN_dev.json")
    candidates=model.retrieve([r["text"] for r in dev],top_k=20,alias_weight=meta["alias_weight"])
    probs=rerank_scores(predictor,dev,candidates)
    grid=[]
    for threshold in (.2,.35,.5,.65,.8):
        metric=term_metrics(dev,rerank_decode(candidates,probs,threshold))
        grid.append({"method":"neural","threshold":threshold,**metric})
    lexical_candidates=model.retrieve([r["text"] for r in dev],alias_weight=meta["alias_weight"])
    baseline=term_metrics(dev,[decode_terms(c,meta["ratio"]) for c in lexical_candidates])
    equal_metric(baseline["micro_f1"],meta["micro_f1"])
    best=max([{"method":"lexical","threshold":None,**baseline},*grid],key=lambda r:r["micro_f1"])
    write_json(a.reports/"cdn_dev_selection.json",{"selection_split":"dev",**best,"candidates":grid,
               "lexical_baseline":baseline,"model_fingerprints":before,
               "dev_sha256":sha256(a.data/"raw/CHIP-CDN/CHIP-CDN_dev.json")})
    test=read_json(a.data/"raw/CHIP-CDN/CHIP-CDN_test.json")
    if best["method"]=="neural":
        cands=model.retrieve([r["text"] for r in test],top_k=20,alias_weight=meta["alias_weight"])
        pred=rerank_decode(cands,rerank_scores(predictor,test,cands),best["threshold"])
    else:
        cands=model.retrieve([r["text"] for r in test],alias_weight=meta["alias_weight"])
        pred=[decode_terms(c,meta["ratio"]) for c in cands]
    write_json(a.predictions/EXPANDED_TASKS["cdn"][0],
               [{"text":r["text"],"normalized_result":"##".join(p)} for r,p in zip(test,pred)])
    if before!={"lexical":fingerprint(lexical),"neural":fingerprint(neural)}:
        raise ValueError("CDN model changed during export")
    return {"model":"cdn_dev_selected","model_fingerprint":before,"dev_metrics":best}


def export_mrg(a):
    directory=a.models/"mrg_retrieval";before=fingerprint(directory)
    model=joblib.load(directory/"retriever.joblib");meta=read_json(directory/"metadata.json")
    dev=read_json(a.data/"mirror_imcs/IMCS-V2_dev.json")
    if model.predict(dev,meta["mode"])!=read_json(directory/"dev_predictions.json"):
        raise ValueError("Reloaded report retrieval predictions changed")
    test=read_json(a.data/"mirror_imcs/IMCS-V2_test.json")
    write_json(a.predictions/EXPANDED_TASKS["mrg"][0],model.predict(test,meta["mode"]))
    if before!=fingerprint(directory):raise ValueError("MRG model changed during export")
    return {"model":directory.name,"model_fingerprint":before,
            "dev_metrics":{k:meta[k] for k in ("rouge_1","rouge_2","rouge_l","average")}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","models","predictions","reports"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=list(EXPANDED_TASKS),default=list(EXPANDED_TASKS))
    p.add_argument("--device",default="cuda");p.add_argument("--cmeee-end",choices=["inclusive","exclusive"],required=True)
    a=p.parse_args();a.predictions.mkdir(parents=True,exist_ok=True);a.reports.mkdir(parents=True,exist_ok=True)
    source=read_json(a.data/"source_manifest.json")
    for path,entry in source["files"].items():
        if sha256(a.data/path)!=entry["sha256"]:raise ValueError("Locked source data changed: "+path)
    for task in a.tasks:
        print({"task":task,"status":"verifying_dev_then_exporting_test"},flush=True)
        result=(export_span(a,task) if task in ("cmeee","imcs_ner") else
                {"dac":export_dac,"sr":export_sr,"cdn":export_cdn,"mrg":export_mrg}[task](a))
        result.update(validate_expansion(task,a.predictions/EXPANDED_TASKS[task][0],a.data,a.cmeee_end))
        result.update({"dev_reload_verified":True,"model_unchanged_during_export":True,
                       "source_manifest_sha256":sha256(a.data/"source_manifest.json")})
        write_json(a.reports/(task+"_verification.json"),result)
        print({"task":task,"status":"verified_exported","dev_metrics":result["dev_metrics"]},flush=True)
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
