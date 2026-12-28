"""Verify, safely restore, and retain identical existing model files."""
import argparse
import hashlib
from pathlib import Path,PurePosixPath
import shutil
import stat
import tempfile
import zipfile
import re

from cblue_project.data import sha256,write_json
from cblue_project.expansion_data import read_json


def restore(parts,project):
    parts,project=Path(parts).resolve(),Path(project).resolve();project.mkdir(parents=True,exist_ok=True)
    manifest=read_json(parts/"top10-models-manifest.json")
    if manifest.get("kind")!="top10_iteration_model_delta":raise ValueError("Wrong model manifest")
    iteration=manifest.get("iteration","top10_20261029")
    if not isinstance(iteration,str) or not re.fullmatch(r"top10_(?:official_)?[0-9]{8}",iteration):
        raise ValueError("Unsafe model iteration")
    expected={r["path"]:r for r in manifest["files"]}
    if len(expected)!=len(manifest["files"]):raise ValueError("Duplicate model paths")
    targets={}
    for name,row in expected.items():
        path=PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not name.startswith(f"cblue_project/artifacts/{iteration}/"):
            raise ValueError("Unsafe model path")
        target=project/Path(*path.parts[1:])
        if not target.resolve().is_relative_to(project):raise ValueError("Target escapes project directory")
        if target.exists() and (not target.is_file() or sha256(target)!=row["sha256"]):
            raise ValueError("Refusing to overwrite a different file: "+name)
        targets[name]=target
    names=[r["filename"] for r in manifest["parts"]]
    if len(set(names))!=len(names) or any(Path(n).name!=n for n in names):raise ValueError("Unsafe/duplicate part names")
    restored=skipped=0
    with tempfile.TemporaryDirectory(prefix="top10-restore-",dir=parts.parent) as temporary:
        archive=Path(temporary)/"models.zip";digest=hashlib.sha256();total=0
        with archive.open("wb") as output:
            for row in manifest["parts"]:
                source=parts/row["filename"]
                if source.stat().st_size!=row["bytes"] or sha256(source)!=row["sha256"]:raise ValueError("Part fingerprint mismatch")
                with source.open("rb") as input_file:
                    while chunk:=input_file.read(2*1024*1024):
                        output.write(chunk);digest.update(chunk);total+=len(chunk)
        if digest.hexdigest()!=manifest["archive_sha256"] or total!=manifest["archive_bytes"]:
            raise ValueError("Combined archive fingerprint mismatch")
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist())!=len(expected) or set(z.namelist())!=set(expected):raise ValueError("Archive inventory mismatch")
            for entry in z.infolist():
                if entry.is_dir() or not stat.S_ISREG(entry.external_attr>>16):raise ValueError("Non-regular model entry")
                row=expected[entry.filename];target=targets[entry.filename]
                if entry.file_size!=row["bytes"]:raise ValueError("Model size mismatch")
                if target.exists():skipped+=1;continue
                target.parent.mkdir(parents=True,exist_ok=True);temporary_file=target.with_name(target.name+".restoring")
                if temporary_file.exists():raise ValueError("Existing partial restore file")
                try:
                    with z.open(entry) as source,temporary_file.open("xb") as output:
                        shutil.copyfileobj(source,output,2*1024*1024)
                    if sha256(temporary_file)!=row["sha256"]:raise ValueError("Restored file fingerprint mismatch")
                    temporary_file.replace(target);restored+=1
                finally:
                    if temporary_file.exists():temporary_file.unlink()
    result={"archive_sha256":manifest["archive_sha256"],"parts_verified":len(names),
            "files_restored":restored,"identical_files_retained":skipped,"all_file_hashes_verified":True}
    write_json(project/"artifacts/reports"/iteration/"model_restore_verification.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parts",required=True);p.add_argument("--project",required=True)
    a=p.parse_args();print(restore(a.parts,a.project),flush=True)
