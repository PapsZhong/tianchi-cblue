"""Run strict schema checks plus pinned official checker classes, then package."""
import argparse
import importlib
from pathlib import Path
import sys
import tempfile
import zipfile

from cblue_project.data import sha256, write_json
from cblue_project.expanded_submission import EXPANDED_TASKS, validate_expansion, package_expansion
from cblue_project.expansion_data import read_json

SPECS={
    "cmeee":("format_checker_CMeEE","CMeEE",["dis","sym","dru","equ","pro","bod","ite","mic","dep"],["start_idx","end_idx","type"]),
    "cdn":("format_checker_CDN","CDN",[],[]),
    "imcs_ner":("format_checker_IMCS_V2_NER","IMCS_NER",["O",*[p+"-"+k for p in ("B","I") for k in ("Symptom","Drug","Drug_Category","Medical_Examination","Operation")]],[]),
    "dac":("format_checker_IMCS_V2_DAC","IMCS_DAC",list(__import__("cblue_project.tasks",fromlist=["EXPANSION_TASKS"]).EXPANSION_TASKS["dac"].labels),[]),
    "sr":("format_checker_IMCS_V2_SR","IMCS_SR",["0","1","2"],[]),
    "mrg":("format_checker_IMCS_V2_MRG","IMCS_MRG",[],["主诉","现病史","辅助检查","既往史","诊断","建议"]),
}


def check_all(data,predictions,checkers,cmeee_end,checker_archive=None):
    data,predictions,checkers=Path(data),Path(predictions),Path(checkers)
    sys.path.insert(0,str(checkers.resolve()))
    result={"source":{"repository":"https://github.com/CBLUEbenchmark/CBLUE",
                      "revision":"6a2c54f6a69265a33181c752a5350277149b8883",
                      "invocation":"official checker classes, with CMeEE-V2 filename configured; strong source checks additionally enforced",
                      "checker_hashes":{p.name:sha256(p) for p in checkers.glob("*.py")}},"checks":[]}
    if checker_archive:
        checker_archive=Path(checker_archive)
        with zipfile.ZipFile(checker_archive) as archive:
            for path in checkers.glob("*.py"):
                if archive.read(path.name)!=path.read_bytes():
                    raise ValueError("Checker differs from official archive: "+path.name)
        result["source"]={"dataset":"https://tianchi.aliyun.com/dataset/95414",
                          "archive":checker_archive.name,"archive_sha256":sha256(checker_archive),
                          "invocation":"official downloaded checker classes plus strong source checks",
                          "checker_hashes":{p.name:sha256(p) for p in checkers.glob("*.py")}}
    manifest_path=data/"source_manifest.json"
    if manifest_path.exists():
        manifest=read_json(manifest_path)
        for name,entry in manifest["files"].items():
            if sha256(data/name)!=entry["sha256"]:raise ValueError("Source data changed: "+name)
        result["data_source"]={"origin":manifest["data_origin"],"manifest_sha256":sha256(manifest_path),
                               "all_locked_files_verified":True}
    raw_dialogs=read_json(data/"mirror_imcs/IMCS-V2_test.json")
    with tempfile.TemporaryDirectory() as temporary:
        for task,(filename,_) in EXPANDED_TASKS.items():
            path=predictions/filename
            row=validate_expansion(task,path,data,cmeee_end)
            module,classname,labels,required=SPECS[task]
            checker=getattr(importlib.import_module(module),classname)(filename,labels,required)
            checker.check_filename(path.name)
            if task in ("imcs_ner","dac","sr"):
                # The official provided template contains empty dialogue dictionaries.
                # Build a label-free ID template from source text so record checks are meaningful.
                template={did:{str(s["sentence_id"]):({} if task=="sr" else "") for s in d["dialogue"]}
                          for did,d in raw_dialogs.items()}
                if task=="sr":
                    for d in template.values():d["global"]={}
                source=Path(temporary)/(task+"_source_ids.json");write_json(source,template)
            elif task=="mrg":source=data/"mirror_imcs/IMCS-V2_test.json"
            elif task=="cmeee":source=data/"mirror_cmeee/CMeEE-V2_test.json"
            else:
                source=Path(temporary)/"cdn_source.json"
                write_json(source,[{**r,"normalized_result":""} for r in read_json(data/"raw/CHIP-CDN/CHIP-CDN_test.json")])
            checker.check_record_number(str(source),str(path))
            if task=="imcs_ner":checker.check_format(str(path),str(data/"mirror_imcs/IMCS-V2_test.json"))
            else:checker.check_format(str(path))
            row.update({"official_checker_passed":True,"checker_class":module+"."+classname})
            result["checks"].append(row)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","predictions","checkers","base-archive","output","report","manifest"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--cmeee-end",choices=["inclusive","exclusive"],required=True)
    p.add_argument("--official-checker-archive")
    p.add_argument("--mdc-source",help="Optional locked official CHIP-MDCFNPC data directory")
    a=p.parse_args();checks=check_all(a.data,a.predictions,a.checkers,a.cmeee_end,a.official_checker_archive)
    if a.mdc_source:
        from cblue_project.clinical_finding import validate_finding, LABELS, FILENAME
        source=Path(a.mdc_source);manifest=read_json(source/"source_manifest.json")
        for name,entry in manifest["files"].items():
            if sha256(source/name)!=entry["sha256"]:raise ValueError("Clinical-finding source changed")
        path=Path(a.predictions)/FILENAME;row=validate_finding(source/FILENAME,path)
        checker=importlib.import_module("format_checker_MDCFNPC").MDCFNPC(FILENAME,list(LABELS),[])
        checker.check_filename(path.name);checker.check_record_number(str(source/FILENAME),str(path))
        checker.check_format(str(path))
        row.update(official_checker_passed=True,checker_class="format_checker_MDCFNPC.MDCFNPC",
                   data_source_manifest_sha256=sha256(source/"source_manifest.json"))
        checks["checks"].append(row)
    write_json(a.report,checks)
    print(package_expansion(a.base_archive,a.predictions,checks,a.output,a.manifest))
