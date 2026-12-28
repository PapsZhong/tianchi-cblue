"""Entity-conditioned clinical finding polarity; features never read attr labels."""
import copy
from collections import Counter
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

from .data import sha256, write_json

LABELS=("阴性","阳性","其他","不标注")
FILENAME="CHIP-MDCFNPC_test.jsonl"
ARCHIVE_SHA256="28ef9919a11e0538ac27cd8aa4f9d35fb75a1672dd46a1ea8cbb5a2650e8c443"


def import_finding_data(archive,output):
    archive,output=Path(archive),Path(output)
    if sha256(archive)!=ARCHIVE_SHA256:raise ValueError("Official clinical-finding archive fingerprint mismatch")
    output.mkdir(parents=True,exist_ok=True);files={}
    with zipfile.ZipFile(archive) as z:
        for split in ("train","dev","test"):
            name=f"CHIP-MDCFNPC_{split}.jsonl"
            members=[m for m in z.infolist() if Path(m.filename).name==name and not m.is_dir()]
            if len(members)!=1 or members[0].file_size>128*1024**2:raise ValueError("Invalid data member")
            target=output/name;payload=z.read(members[0])
            if target.exists():
                if target.read_bytes()!=payload:raise ValueError("Existing data differs")
            else:target.write_bytes(payload)
            files[name]={"sha256":sha256(target)}
    manifest={"source":"authenticated Tianchi dataset 95414","file_id":1979739,
              "archive_sha256":ARCHIVE_SHA256,"files":files}
    path=output/"source_manifest.json";payload=(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError("Existing source manifest differs")
    else:path.write_bytes(payload)
    return manifest


def read_dialogs(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def finding_rows(dialogs,labeled=True):
    rows=[]
    for dialog in dialogs:
        sentences=dialog["dialog_info"]
        for si,sentence in enumerate(sentences):
            text=sentence["text"]
            context="\n".join(f'{s["sender"]}：{s["text"]}'
                              for i,s in enumerate(sentences[max(0,si-2):si+3],max(0,si-2)) if i!=si)
            for ei,entity in enumerate(sentence["ner"]):
                start,end=entity["range"]
                if type(start)!=int or type(end)!=int or not 0<=start<=len(text) or end<start:
                    raise ValueError("Invalid clinical-finding character range")
                if text[start:end]!=entity.get("mention",text[start:end]):
                    raise ValueError("Provided finding mention differs from its text slice")
                key=(str(dialog["dialog_id"]),str(sentence["sentence_id"]),start,end)
                near=(f'{sentence["sender"]}：'+text[max(0,start-40):start]+"【目标】"+
                      text[start:end]+"【结束】"+text[end:end+40]+" 标准名："+entity.get("name","")+
                      " 提及："+entity.get("mention",""))
                row={"id":(*key,ei),"official_key":key,"near":near,"context":context,
                     "provided_end_beyond_text":end>len(text),
                     "mention_matches_offsets":text[start:end]==entity.get("mention",text[start:end])}
                if labeled:
                    if entity["attr"] not in LABELS:raise ValueError("Unknown clinical-finding label")
                    row["label"]=entity["attr"]
                rows.append(row)
    return rows


def encode(model,rows,fit=False):
    matrices=[]
    for key,weight in (("near",1.),("context",.5)):
        vectorizer=model[key]
        values=[r[key] for r in rows]
        matrix=vectorizer.fit_transform(values) if fit else vectorizer.transform(values)
        matrices.append(matrix*weight)
    return hstack(matrices,format="csr")


def scores(gold,pred):
    return {"macro_f1":float(f1_score(gold,pred,labels=list(LABELS),average="macro",zero_division=0)),
            "accuracy":float(accuracy_score(gold,pred)),
            "per_class":classification_report(gold,pred,labels=list(LABELS),output_dict=True,zero_division=0)}


def fill_predictions(dialogs,labels):
    result=copy.deepcopy(dialogs);index=0
    for dialog in result:
        for sentence in dialog["dialog_info"]:
            for entity in sentence["ner"]:
                if index>=len(labels) or labels[index] not in LABELS:raise ValueError("Invalid prediction")
                entity["attr"]=str(labels[index]);index+=1
    if index!=len(labels):raise ValueError("Prediction count mismatch")
    return result


def write_jsonl(path,dialogs):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in dialogs),encoding="utf-8")


def validate_finding(source,prediction):
    raw=read_dialogs(source);pred=read_dialogs(prediction)
    original=finding_rows(raw,False);actual=finding_rows(pred,True)
    if [r["id"] for r in original]!=[r["id"] for r in actual]:raise ValueError("Finding IDs/order changed")
    a,b=copy.deepcopy(raw),copy.deepcopy(pred)
    for dialogs in (a,b):
        for dialog in dialogs:
            for sentence in dialog["dialog_info"]:
                for entity in sentence["ner"]:entity.pop("attr",None)
    if a!=b:raise ValueError("Submission changed fields other than attr")
    if Path(prediction).name!=FILENAME:raise ValueError("Wrong clinical-finding filename")
    return {"task":"mdc","task_ids":[98],"filename":FILENAME,"count":len(actual),
            "dialogues":len(raw),"raw_sha256":sha256(source),"prediction_sha256":sha256(prediction)}


def train_finding(source,output,prediction):
    source,output=Path(source),Path(output)
    if (output/"model.joblib").exists():raise ValueError("Use a new output directory")
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"source_manifest.json").read_text())
    for name,entry in manifest["files"].items():
        if sha256(source/name)!=entry["sha256"]:raise ValueError("Locked clinical-finding data changed")
    splits={k:read_dialogs(source/f"CHIP-MDCFNPC_{k}.jsonl") for k in ("train","dev","test")}
    train=finding_rows(splits["train"]);dev=finding_rows(splits["dev"])
    model={"near":TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,max_features=120000,
                                   sublinear_tf=True,dtype=np.float32),
           "context":TfidfVectorizer(analyzer="char",ngram_range=(1,2),min_df=2,max_features=80000,
                                      sublinear_tf=True,dtype=np.float32)}
    x=encode(model,train,True);y=[r["label"] for r in train]
    print({"train_rows":len(train),"features":x.shape[1],"train_nnz":x.nnz},flush=True)
    classifier=LinearSVC(C=1.,class_weight="balanced",dual="auto",max_iter=5000,random_state=42)
    classifier.fit(x,y);model["classifier"]=classifier
    dev_predictions=classifier.predict(encode(model,dev));metric=scores([r["label"] for r in dev],dev_predictions)
    majority=Counter(y).most_common(1)[0][0]
    baseline=scores([r["label"] for r in dev],[majority]*len(dev))
    keyed={r["official_key"]:(r["label"],p) for r,p in zip(dev,dev_predictions)}
    keyed_metric=scores([x[0] for x in keyed.values()],[x[1] for x in keyed.values()])
    write_json(output/"metrics.json",{"evaluation_split":"current_official_dev",**metric,"majority":baseline,
                                     "last_value_per_official_checker_key":keyed_metric})
    config={"model_type":"entity_conditioned_char_tfidf_svm","labels":list(LABELS),"C":1.,
            "class_weight":"balanced","seed":42,"near_ngram":[1,3],"context_ngram":[1,2],
            "context_weight":.5,"neighbor_utterances_each_side":2,"target_window_chars_each_side":40,
            "max_iter":5000,"selection":"one fixed configuration; current official dev evaluation",
            "tfidf_fit_corpus":"train only","features":"text, sender, provided entity/name/range; attr excluded"}
    write_json(output/"metadata.json",config);write_json(output/"training_config.json",config)
    write_json(output/"data_audit.json",{"data_origin":"authenticated_tianchi_95414_20261030",
               "splits":{k:{"sha256":sha256(source/f"CHIP-MDCFNPC_{k}.jsonl"),"dialogues":len(d),
                             "findings":len(finding_rows(d,k!="test"))} for k,d in splits.items()},
               "class_counts":dict(Counter(y)),"train_offset_mismatches":sum(not r["mention_matches_offsets"] for r in train),
               "train_duplicate_official_keys":len(train)-len({r["official_key"] for r in train}),
               "dev_duplicate_official_keys":len(dev)-len(keyed),
               "empty_training_mentions":sum(r["id"][2]==r["id"][3] for r in train),
               "provided_end_beyond_text":{k:sum(r["provided_end_beyond_text"] for r in finding_rows(d,k!="test"))
                                            for k,d in splits.items()},
               "dev_offset_mismatches":sum(not r["mention_matches_offsets"] for r in dev)})
    joblib.dump(model,output/"model.joblib");before=sha256(output/"model.joblib")
    restored=joblib.load(output/"model.joblib")
    if not np.array_equal(dev_predictions,restored["classifier"].predict(encode(restored,dev))):
        raise ValueError("Reloaded dev predictions differ")
    test=finding_rows(splits["test"],False)
    write_jsonl(prediction,fill_predictions(splits["test"],restored["classifier"].predict(encode(restored,test))))
    result=validate_finding(source/FILENAME,prediction)
    if sha256(output/"model.joblib")!=before:raise ValueError("Model changed during export")
    result.update(dev_reload_verified=True,model_unchanged_during_export=True,model_sha256=before,
                  dev_metrics=metric,majority_dev=baseline,official_checker_passed=False)
    result["dev_last_value_per_official_checker_key"]=keyed_metric
    return result
