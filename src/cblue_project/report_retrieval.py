"""IMCS report retrieval baseline, trained on train dialogues/reports only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import sha256, write_json
from .expansion_data import read_json

FIELDS=("主诉","现病史","辅助检查","既往史","诊断","建议")


def report_text(report):
    return "".join(k+"："+report[k] for k in FIELDS)


def dialog_text(dialog, mode="full"):
    chief=dialog.get("self_report",dialog.get("self-report",""))
    if mode=="chief":return chief
    return chief+"\n"+"\n".join(s["sentence"] for s in dialog["dialogue"])


def score_report(pair):
    from rouge import Rouge
    pred,refs=pair;values=[]
    for target in refs:
        try:
            score=Rouge().get_scores(" ".join(report_text(pred))," ".join(report_text(target)))[0]
            values.append([score[k]["f"] for k in ("rouge-1","rouge-2","rouge-l")])
        except ValueError:values.append([0.,0.,0.])
    return np.mean(values,axis=0).tolist()


class ReportRetriever:
    def __init__(self, dialogs):
        self.ids=list(dialogs)
        self.reports=[dialogs[k]["report"][0] for k in self.ids]
        self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(1,3),sublinear_tf=True,
                                        min_df=2,dtype=np.float32)
        self.full=self.vectorizer.fit_transform([dialog_text(d) for d in dialogs.values()])
        self.chief=self.vectorizer.transform([dialog_text(d,"chief") for d in dialogs.values()])

    def predict(self, dialogs, mode="full"):
        full=self.vectorizer.transform([dialog_text(d) for d in dialogs.values()])
        chief=self.vectorizer.transform([dialog_text(d,"chief") for d in dialogs.values()])
        scores=(full@self.full.T).toarray()
        if mode=="mixed":scores=.6*scores+.4*(chief@self.chief.T).toarray()
        nearest=np.argmax(scores,axis=1)
        return {did:dict(self.reports[int(i)]) for did,i in zip(dialogs,nearest)}


def fit_report_retrieval(source, output):
    source,output=Path(source),Path(output)
    if (output/"metadata.json").exists():raise ValueError("Use a new output directory")
    output.mkdir(parents=True,exist_ok=True)
    train=read_json(source/"IMCS-V2_train.json");dev=read_json(source/"IMCS-V2_dev.json")
    model=ReportRetriever(train);choices=[]
    for mode in ("full","mixed"):
        preds=model.predict(dev,mode)
        with ProcessPoolExecutor(max_workers=4) as pool:
            values=list(pool.map(score_report,[(preds[did],d["report"]) for did,d in dev.items()],chunksize=16))
        mean=np.mean(values,axis=0)
        metric={"mode":mode,"rouge_1":float(mean[0]),"rouge_2":float(mean[1]),
                "rouge_l":float(mean[2]),"average":float(mean.mean())}
        print(metric,flush=True);choices.append(metric)
    best=max(choices,key=lambda x:x["average"])
    joblib.dump(model,output/"retriever.joblib")
    write_json(output/"metadata.json",{"model_type":"imcs_report_retriever","selection_split":"dev",**best})
    write_json(output/"metrics.json",{"evaluation_split":"dev",**best,"candidates":choices,
               "note":"Character ROUGE F1 averaged over both reference reports and ROUGE-1/2/L; organizer evaluation script."})
    write_json(output/"data_audit.json",{"train_sha256":sha256(source/"IMCS-V2_train.json"),
               "dev_sha256":sha256(source/"IMCS-V2_dev.json"),"train_count":len(train),"dev_count":len(dev),
               "data_origin":"hf_mirror_pending_official_comparison","fit_corpus":"train dialogues only"})
    write_json(output/"dev_predictions.json",model.predict(dev,best["mode"]))
    return best
