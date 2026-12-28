"""Traceable lexical retrieval baseline for CHIP-CDN; no dev/test fitting."""
import re
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import sha256, split_path, write_json
from .expansion_data import read_json


def clean_term(text):
    text=unicodedata.normalize("NFKC",text).lower()
    return re.sub(r"[\s\ufeff，,。.;；:：、()（）\[\]【】]", "", text)


def xlsx_terms(path):
    """Read the published dictionary's B column without an Excel dependency."""
    ns={"m":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        strings=["".join(x.itertext()) for x in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si",ns)]
        sheet=ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        terms=[]
        for row in sheet.findall("m:sheetData/m:row",ns):
            for cell in row.findall("m:c",ns):
                if re.fullmatch(r"B\d+",cell.attrib.get("r","")):
                    value=cell.find("m:v",ns)
                    if value is not None:
                        text=strings[int(value.text)] if cell.get("t")=="s" else value.text
                        if text:terms.append(text)
    return list(dict.fromkeys(terms))


class NormalizationRetriever:
    def __init__(self, terms, train):
        self.terms=list(dict.fromkeys([*terms,*[t for row in train for t in row["normalized_result"].split("##")]]))
        self.lookup={t:i for i,t in enumerate(self.terms)}
        self.train_targets=[[self.lookup[t] for t in r["normalized_result"].split("##")] for r in train]
        self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(1,3),sublinear_tf=True,dtype=np.float32)
        self.matrix=self.vectorizer.fit_transform([clean_term(t) for t in self.terms]+[clean_term(r["text"]) for r in train])
        self.dictionary=self.matrix[:len(self.terms)];self.aliases=self.matrix[len(self.terms):]

    def retrieve(self, texts, top_k=30, alias_weight=.35, batch_size=64):
        output=[]
        for offset in range(0,len(texts),batch_size):
            query=self.vectorizer.transform([clean_term(t) for t in texts[offset:offset+batch_size]])
            score=(query@self.dictionary.T).toarray()
            if alias_weight:
                neighbors=(query@self.aliases.T).toarray()
                for bi,row in enumerate(neighbors):
                    top=np.argpartition(-row,min(4,len(row)-1))[:5]
                    for index in top:
                        for term_id in self.train_targets[index]:
                            score[bi,term_id]=max(score[bi,term_id],float(row[index])*(1+alias_weight))
            k=min(top_k,len(self.terms))
            ids=np.argpartition(-score,k-1,axis=1)[:,:k]
            for bi,candidates in enumerate(ids):
                candidates=sorted(candidates,key=lambda i:(-float(score[bi,i]),int(i)))
                output.append([(self.terms[i],float(score[bi,i])) for i in candidates])
        return output


def decode_terms(candidates, ratio=1.1):
    return [t for t,s in candidates[:3] if t==candidates[0][0] or s>=candidates[0][1]*ratio]


def term_metrics(rows, predictions):
    tp=p=g=0
    if len(rows)!=len(predictions):raise ValueError("Prediction count mismatch")
    for row,pred in zip(rows,predictions):
        a=set(row["normalized_result"].split("##"));b=set(pred)
        tp+=len(a&b);p+=len(b);g+=len(a)
    return {"micro_f1":2*tp/max(1,p+g),"precision":tp/max(1,p),"recall":tp/max(1,g),
            "tp":tp,"predicted":p,"gold":g}


def fit_normalization(source, output):
    source,output=Path(source),Path(output)
    if (output/"metadata.json").exists():raise ValueError("Use a new output directory")
    output.mkdir(parents=True,exist_ok=True)
    train=read_json(source/"CHIP-CDN_train.json");dev=read_json(source/"CHIP-CDN_dev.json")
    dictionary=next(source.glob("*.xlsx"))
    model=NormalizationRetriever(xlsx_terms(dictionary),train)
    choices=[];retrieval={}
    for weight in (0.,.35):
        candidates=model.retrieve([r["text"] for r in dev],alias_weight=weight)
        retrieval[str(weight)]=candidates
        recall=sum(len(set(r["normalized_result"].split("##")) & {t for t,s in c}) for r,c in zip(dev,candidates))/sum(len(set(r["normalized_result"].split("##"))) for r in dev)
        for ratio in (.85,.95,1.1):
            pred=[decode_terms(c,ratio) for c in candidates]
            choices.append({"alias_weight":weight,"ratio":ratio,"candidate_recall_at_30":recall,**term_metrics(dev,pred)})
    best=max(choices,key=lambda x:x["micro_f1"])
    joblib.dump(model,output/"retriever.joblib")
    write_json(output/"metadata.json",{"model_type":"cdn_lexical_retriever","selection_split":"dev",**best})
    write_json(output/"metrics.json",{"evaluation_split":"dev",**best,"candidates":choices})
    write_json(output/"dev_candidates.json",retrieval[str(best["alias_weight"])])
    write_json(output/"data_audit.json",{"data_origin":"paddlenlp_mirror_checksum_verified",
               "train_sha256":sha256(source/"CHIP-CDN_train.json"),"dev_sha256":sha256(source/"CHIP-CDN_dev.json"),
               "dictionary_sha256":sha256(dictionary),"train_count":len(train),"dev_count":len(dev),
               "dictionary_terms":len(model.terms),"fit_corpus":"official candidate dictionary and train only"})
    return best


def prepare_rerank_data(source, retriever_dir, output, negatives=5, top_k=20):
    source,retriever_dir,output=Path(source),Path(retriever_dir),Path(output)
    if (output/"manifest.json").exists():raise ValueError("Use a new output directory")
    retriever=joblib.load(retriever_dir/"retriever.joblib")
    meta=read_json(retriever_dir/"metadata.json")
    manifest={"data_origin":"paddlenlp_mirror_checksum_verified_derived_reranker_pairs",
              "files":{},"negative_candidates":negatives,"dev_candidates":top_k,
              "retriever_metadata_sha256":sha256(retriever_dir/"metadata.json"),"source_files":{}}
    for split in ("train","dev"):
        source_file=source/f"CHIP-CDN_{split}.json";data=read_json(source_file)
        candidates=retriever.retrieve([r["text"] for r in data],top_k=top_k,alias_weight=meta["alias_weight"])
        rows=[]
        for i,(record,cands) in enumerate(zip(data,candidates)):
            gold=set(record["normalized_result"].split("##"))
            terms=([*sorted(gold),*[t for t,s in cands if t not in gold][:negatives]]
                   if split=="train" else [t for t,s in cands])
            for ci,term in enumerate(terms):
                rows.append({"id":f"{i}/{ci}","text":record["text"],"candidate":term,
                             "label":"1" if term in gold else "0"})
        path=split_path(output,"cdn_rerank",split);write_json(path,rows)
        manifest["files"][str(path.relative_to(output))]=sha256(path)
        manifest["source_files"][source_file.name]={"sha256":sha256(source_file),"pairs":len(rows)}
    write_json(output/"manifest.json",manifest)
    return manifest
