"""Strict validators for heterogeneous CBLUE3 files and reproducible packaging."""
import csv
from pathlib import Path
import zipfile

from .data import sha256, write_json
from .expansion_data import read_json
from .report_retrieval import FIELDS
from .tasks import EXPANSION_TASKS

EXPANDED_TASKS={
    "cmeee":("CMeEE-V2_test.json",[90]),
    "cdn":("CHIP-CDN_test.json",[94]),
    "imcs_ner":("IMCS-V2-NER_test.json",[103]),
    "dac":("IMCS-V2-DAC_test.json",[104]),
    "sr":("IMCS-V2-SR_test.json",[105,106]),
    "mrg":("IMCS-V2-MRG_test.json",[107]),
}
BIO_TAGS={"O",*[p+"-"+k for p in ("B","I") for k in
                ("Symptom","Drug","Drug_Category","Medical_Examination","Operation")]}


def validate_expansion(task, prediction, data, cmeee_end="inclusive"):
    prediction,data=Path(prediction),Path(data);result=read_json(prediction)
    filename,ids=EXPANDED_TASKS[task]
    if prediction.name!=filename:raise ValueError("Wrong submission filename")
    if task in ("cmeee","cdn"):
        source=data/("mirror_cmeee/CMeEE-V2_test.json" if task=="cmeee" else "raw/CHIP-CDN/CHIP-CDN_test.json")
        raw=read_json(source)
        if not isinstance(result,list) or len(raw)!=len(result):raise ValueError("Record count mismatch")
        for gold,row in zip(raw,result):
            if row.get("text")!=gold["text"]:raise ValueError("Source text/order changed")
            if task=="cdn":
                answer=row.get("normalized_result")
                if not isinstance(answer,str) or not answer.strip():raise ValueError("Empty normalized answer")
                if len(answer.split("##"))!=len(set(answer.split("##"))) or any(not s for s in answer.split("##")):
                    raise ValueError("Duplicate/empty normalized label")
            else:
                if cmeee_end not in ("inclusive","exclusive"):raise ValueError("Unknown end convention")
                if not isinstance(row.get("entities"),list):raise ValueError("Missing entity list")
                seen=set()
                for entity in row["entities"]:
                    a,b,k=entity["start_idx"],entity["end_idx"],entity["type"]
                    end=b+1 if cmeee_end=="inclusive" else b
                    if type(a)!=int or type(b)!=int or not 0<=a<end<=len(row["text"]):
                        raise ValueError("Invalid character boundary")
                    if k not in ("dis","sym","dru","equ","pro","bod","ite","mic","dep"):
                        raise ValueError("Unknown entity type")
                    if "entity" in entity and entity["entity"]!=row["text"][a:end]:raise ValueError("Entity text mismatch")
                    if (a,b,k) in seen:raise ValueError("Duplicate entity")
                    seen.add((a,b,k))
        count=len(raw)
    else:
        source=data/"mirror_imcs/IMCS-V2_test.json";raw=read_json(source)
        if not isinstance(result,dict) or set(result)!=set(raw):raise ValueError("Dialogue IDs changed")
        norms={r["norm"] for r in csv.DictReader((data/"mirror_imcs/symptom_norm.csv").open(encoding="utf-8-sig"))}
        if task=="sr":
            train_source=data/"mirror_imcs/IMCS-V2_train.json"
            if train_source.exists():
                norms.update(n for d in read_json(train_source).values() for s in d["dialogue"]
                             for n in s.get("symptom_norm",[]) if n)
        count=0
        for did,dialog in raw.items():
            sentences={str(s["sentence_id"]):s for s in dialog["dialogue"]};pred=result[did]
            expected=set(FIELDS) if task=="mrg" else set(sentences)|({"global"} if task=="sr" else set())
            if not isinstance(pred,dict) or set(pred)!=expected:raise ValueError("Sentence IDs/report fields changed")
            if task=="mrg":
                if any(not isinstance(pred[k],str) for k in FIELDS):raise ValueError("Report fields must be strings")
                count+=1;continue
            for sid,sentence in sentences.items():
                value=pred[sid];count+=1
                if task=="dac" and value not in EXPANSION_TASKS["dac"].labels:raise ValueError("Unknown dialogue act")
                if task=="imcs_ner":
                    if not isinstance(value,str):raise ValueError("BIO result must be string")
                    tags=value.split()
                    if len(tags)!=len(sentence["sentence"]) or any(t not in BIO_TAGS for t in tags):
                        raise ValueError("BIO/text length or tag mismatch")
                    for i,tag in enumerate(tags):
                        if tag.startswith("I-") and (i==0 or tags[i-1] not in ("B-"+tag[2:],tag)):
                            raise ValueError("Orphan I tag")
            if task=="sr":
                for sym in pred.values():
                    if not isinstance(sym,dict) or any(k not in norms or v not in ("0","1","2") for k,v in sym.items()):
                        raise ValueError("Invalid normalized symptom/state")
    return {"task":task,"filename":filename,"task_ids":ids,"count":count,
            "raw_sha256":sha256(source),"prediction_sha256":sha256(prediction),
            "cmeee_end":cmeee_end if task=="cmeee" else None}


def package_expansion(base_archive, expanded, checks, output, manifest_output, baseline_job_id=50284,
                      expected_baseline_sha256="3974828fd7f868688a849663b7ad27703490c10786d894421a83b33494c4f9ae"):
    """Preserve all five evaluated baseline files byte-for-byte."""
    base_archive,expanded,output=Path(base_archive),Path(expanded),Path(output)
    if sha256(base_archive)!=expected_baseline_sha256:raise ValueError("Wrong evaluated baseline archive fingerprint")
    expected={"KUAKE-QIC_test.json","KUAKE-QTR_test.json","KUAKE-QQR_test.json",
              "CHIP-STS_test.json","CHIP-CTC_test.json"}
    rows=checks["checks"]
    supported={**EXPANDED_TASKS,"mdc":("CHIP-MDCFNPC_test.jsonl",[98])}
    tasks={r["task"] for r in rows}
    if not set(EXPANDED_TASKS)<=tasks<=set(supported) or len(tasks)!=len(rows):
        raise ValueError("Incomplete or duplicate expanded checks")
    payload={}
    with zipfile.ZipFile(base_archive) as archive:
        if set(archive.namelist())!=expected:raise ValueError("Wrong five-task baseline archive")
        for name in sorted(expected):payload[name]=archive.read(name)
    for row in rows:
        if row.get("official_checker_passed") is not True:raise ValueError("Official checker has not passed")
        if row["filename"]!=supported[row["task"]][0]:raise ValueError("Wrong expanded filename")
        if row["task_ids"]!=supported[row["task"]][1]:raise ValueError("Wrong expanded task IDs")
        path=expanded/row["filename"]
        if sha256(path)!=row["prediction_sha256"]:raise ValueError("Predictions changed after validation")
        payload[path.name]=path.read_bytes()
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(payload.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:raise ValueError("ZIP integrity check failed")
    temporary.replace(output)
    if output.stat().st_size>100*1024*1024:raise ValueError("Submission exceeds site size limit")
    manifest={"status":"prepared_not_submitted","goal":"official overall rank <= 10",
              "baseline_job_id":baseline_job_id,"baseline_archive_sha256":sha256(base_archive),
              "baseline_files_byte_identical":True,"archive_sha256":sha256(output),
              "archive_bytes":output.stat().st_size,"filename":output.name,
              "task_ids":sorted([96,97,99,100,101,*[i for r in rows for i in r["task_ids"]]]),
              "files":rows,"official_job_id":None,"official_score":None,"official_rank":None,
              "official_current_data_byte_identity_verified":bool(
                  checks.get("data_source",{}).get("all_locked_files_verified") and
                  checks.get("data_source",{}).get("origin","").startswith("authenticated_tianchi_")),
              "data_source":checks.get("data_source")}
    write_json(manifest_output,manifest);return manifest
