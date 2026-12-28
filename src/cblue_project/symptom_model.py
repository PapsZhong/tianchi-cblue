"""Joint normalized-symptom/state prediction, with text-only dialogue context."""
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import sha256, write_json
from .expansion_data import dialogue_rows, read_json, sentence_symptoms
from .span_model import multilabel_loss


def symptom_rows(dialogs, labeled=True):
    rows = dialogue_rows(dialogs, False)
    if labeled:
        gold = {f'{did}/{s["sentence_id"]}': sentence_symptoms(s)
                for did, d in dialogs.items() for s in d["dialogue"]}
        for row in rows: row["symptoms"] = gold[row["id"]]
    return rows


def symptom_predictions(logits, norms, threshold):
    scores = np.asarray(logits).reshape(-1, len(norms), 3)
    states=scores.argmax(axis=-1)
    keep=scores.max(axis=-1)>threshold
    return [{norms[i]:str(int(state[i])) for i in np.flatnonzero(mask)}
            for mask,state in zip(keep,states)]


def merge_symptoms(rows, predictions, logits=None, norms=None, mode="priority"):
    merged, confidence = {}, {}
    priority = {"2": 0, "0": 1, "1": 2}
    lookup = {n:i for i,n in enumerate(norms or [])}
    for ri, (row, pred) in enumerate(zip(rows, predictions)):
        did = row["dialog_id"]
        target = merged.setdefault(did, {})
        for norm, state in pred.items():
            score = float(logits[ri, lookup[norm]*3+int(state)]) if logits is not None else 0.
            key = did, norm
            use = (priority[state] > priority.get(target.get(norm), -1) if mode=="priority"
                   else score > confidence.get(key, -math.inf))
            if use:
                target[norm] = state; confidence[key] = score
    return merged


def map_f1(golds, preds):
    tp = p = g = 0
    if len(golds) != len(preds): raise ValueError("Prediction count mismatch")
    for gold, pred in zip(golds, preds):
        a,b=set(gold.items()),set(pred.items());tp+=len(a&b);p+=len(b);g+=len(a)
    return {"micro_f1": 2*tp/max(1,p+g), "precision": tp/max(1,p), "recall": tp/max(1,g),
            "tp":tp,"predicted":p,"gold":g}


def select_symptoms(rows, dialogs, logits, norms):
    local_choices, global_choices = [], []
    for t in (-1., 0., 1.):
        preds = symptom_predictions(logits, norms, t)
        local_choices.append((t, map_f1([r["symptoms"] for r in rows], preds)))
        for mode in ("priority", "confidence"):
            glob = merge_symptoms(rows, preds, logits, norms, mode)
            metric = map_f1([d["implicit_info"]["Symptom"] for d in dialogs.values()],
                            [glob.get(did,{}) for did in dialogs])
            global_choices.append((t, mode, metric))
    local = max(local_choices, key=lambda x:(x[1]["micro_f1"],-abs(x[0])))
    glob = max(global_choices, key=lambda x:(x[2]["micro_f1"],-abs(x[0])))
    return {"local_threshold":local[0],"global_threshold":glob[0],"global_mode":glob[1],
            "utterance":local[1],"dialogue":glob[2],
            "mean_f1":(local[1]["micro_f1"]+glob[2]["micro_f1"])/2}


def tokenized(tokenizer, rows, maximum):
    return tokenizer([r["utterance"] for r in rows], [r["context"] for r in rows],
                     truncation=True, max_length=maximum)


def batch_inputs(tokenizer, encoded, indices, device):
    return {k:v.to(device) for k,v in tokenizer.pad(
        [{k:v[i] for k,v in encoded.items()} for i in indices], return_tensors="pt").items()}


@torch.inference_mode()
def predict_symptom_logits(model, tokenizer, rows, max_length, batch_size, device):
    encoded = tokenized(tokenizer, rows, max_length); result=[];model.eval()
    for offset in range(0,len(rows),batch_size):
        ids=list(range(offset,min(offset+batch_size,len(rows))))
        result.append(model(**batch_inputs(tokenizer,encoded,ids,device)).logits.float().cpu().numpy())
    return np.concatenate(result)


def train_symptoms(source, base, output, epochs=5, batch_size=64, max_length=192, seed=42,
                   data_origin="hf_mirror_pending_official_comparison"):
    source, output = Path(source),Path(output)
    if (output/"checkpoint").exists(): raise ValueError("Use a new output directory")
    output.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    train_dialogs=read_json(source/"IMCS-V2_train.json");dev_dialogs=read_json(source/"IMCS-V2_dev.json")
    train=symptom_rows(train_dialogs);dev=symptom_rows(dev_dialogs)
    norms=[r["norm"] for r in csv.DictReader((source/"symptom_norm.csv").open(encoding="utf-8-sig"))]
    if len(set(norms))!=len(norms): raise ValueError("Duplicate symptom dictionary entries")
    # Current official training gold contains one label absent from mappings.json.
    # Keep that training target; extend only from train, never from dev/test.
    schema_size=len(norms)
    extra_train_norms=sorted({n for r in train for n in r["symptoms"]}-set(norms))
    norms+=extra_train_norms
    lookup={n:i for i,n in enumerate(norms)}
    # Retain all positive utterances and a fixed, equally sized text-only negative sample.
    rng=random.Random(seed);positive=[r for r in train if r["symptoms"]]
    negative=[r for r in train if not r["symptoms"]]
    sampled=positive+rng.sample(negative,min(len(positive),len(negative)))
    tokenizer=AutoTokenizer.from_pretrained(base)
    model=AutoModelForSequenceClassification.from_pretrained(base,num_labels=len(norms)*3).to("cuda")
    encoded=tokenized(tokenizer,sampled,max_length)
    target=np.zeros((len(sampled),len(norms)*3),dtype=np.float32)
    for ri,row in enumerate(sampled):
        for norm,state in row["symptoms"].items():target[ri,lookup[norm]*3+int(state)]=1.
    groups=[{"params":[p for n,p in model.named_parameters() if
                       any(k in n.lower() for k in ("bias","layernorm"))==no_decay],
             "weight_decay":0. if no_decay else .01} for no_decay in (False,True)]
    optimizer=torch.optim.AdamW(groups,lr=3e-5)
    steps=epochs*math.ceil(len(sampled)/batch_size)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*.1),steps)
    config={"model_type":"normalized_symptom_multilabel","norms":norms,"max_length":max_length,
            "epochs":epochs,"batch_size":batch_size,"seed":seed,"learning_rate":3e-5,
            "precision":"bf16","inference_precision":"fp32","negative_sampling":"1:1 fixed seed",
            "threshold_candidates":[-1.,0.,1.],"aggregation_candidates":["priority","confidence"],
            "selection":"dev mean utterance/dialogue micro F1", "base":str(base),
            "pretrained_source":read_json(Path(base)/"source_model.json")}
    write_json(output/"training_config.json",config)
    write_json(output/"data_audit.json",{"data_origin":data_origin,
               "train_sha256":sha256(source/"IMCS-V2_train.json"),"dev_sha256":sha256(source/"IMCS-V2_dev.json"),
               "symptom_dictionary_sha256":sha256(source/"symptom_norm.csv"),"full_train_rows":len(train),
               "schema_vocabulary_size":schema_size,"extra_train_norms":extra_train_norms,
               "model_vocabulary_size":len(norms),
               "unseen_dev_gold_labels":sorted({n for r in dev for n in r["symptoms"]}-set(norms)),
               "sampled_train_rows":len(sampled),"positive_train_rows":len(positive),"dev_rows":len(dev)})
    history=[];best=-1.;stale=0
    for epoch in range(1,epochs+1):
        start=time.monotonic();order=list(range(len(sampled)));rng.shuffle(order);model.train();loss_sum=0.
        for offset in range(0,len(order),batch_size):
            indices=order[offset:offset+batch_size];inputs=batch_inputs(tokenizer,encoded,indices,"cuda")
            gold=torch.from_numpy(target[indices]).to("cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=multilabel_loss(model(**inputs).logits.float()[:,None,:],gold[:,None,:])
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step()
            loss_sum+=loss.item()*len(indices)
            if offset//batch_size%100==0:
                print({"epoch":epoch,"batch":offset//batch_size,"loss":loss.item(),
                       "seconds":time.monotonic()-start},flush=True)
        logits=predict_symptom_logits(model,tokenizer,dev,max_length,batch_size,"cuda")
        selection=select_symptoms(dev,dev_dialogs,logits,norms)
        history.append({"epoch":epoch,"loss":loss_sum/len(sampled),"seconds":time.monotonic()-start,**selection})
        print(history[-1],flush=True);write_json(output/"history.json",history)
        if selection["mean_f1"]>best:
            best=selection["mean_f1"];stale=0
            model.save_pretrained(output/"checkpoint");tokenizer.save_pretrained(output/"checkpoint")
            write_json(output/"metadata.json",{**config,"best_epoch":epoch,**selection})
            write_json(output/"metrics.json",{"evaluation_split":"dev",**selection})
            np.savez_compressed(output/"dev_logits.npz",logits=logits)
        else:
            stale+=1
            if stale>=2:break
    return history
