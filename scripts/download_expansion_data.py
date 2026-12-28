"""Download locked public mirrors; never claim Tianchi byte identity without comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

from cblue_project.data import sha256, write_json

HF_SOURCES = {
    "mirror_imcs": ("Aunderline/IMCS-V2-NER", "465c9faaaccf6e94e255d43a697e84934e4a12c1", {
        "IMCS-V2_train.json": "2760c987d0f438785992ed7e7a622ea1a45ad9231506f4f926e8dce840d3d117",
        "IMCS-V2_dev.json": "e1c354383a9b3769015411651ad362ce4bd8fb4944cf46fe1114b474ab9bee80",
        "IMCS-V2_test.json": "46ee2e8bbffdc722cad7b813e5d8223c5842904924a164faaf0db523e7c0f09d",
        "symptom_norm.csv": "02976d712950cbed9e36918508572a7967ff6b6e9ee82cd03b436f9d59210232",
        "IMCS-V2-NER_test.json": "5f6d992e68ca4923aa9c3c4d2f02f19ebb5c25b90ca3489e5a5e5de1d4d39d06",
    }),
    "mirror_cmeee": ("Aunderline/CMeEE-V2", "be332aad11c0eef08bfc2b33152db0cdbc5d0279", {
        "CMeEE-V2_train.json": "31bbb2fc558c6358889fac342290a376fed8b59af0a3921269c9fac55324b106",
        "CMeEE-V2_dev.json": "79352890edd0223ac42288bdf3e7c2862c8227d65b532e760457620ef5b23acc",
        "CMeEE-V2_test.json": "dca7d9b7cf820947bba68e14557908fdc63e9286add1b4bc34f78f245e0c7ecf",
    }),
}


def download(url, path, expected, algorithm="sha256"):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if hashlib.new(algorithm,path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Existing file checksum mismatch: {path}")
        return
    temporary=path.with_suffix(path.suffix+".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as response,temporary.open("wb") as handle:
                size=0
                while chunk:=response.read(1024*1024):
                    size+=len(chunk)
                    if size>256*1024*1024:raise ValueError("Source exceeds 256 MiB limit")
                    handle.write(chunk)
            if hashlib.new(algorithm,temporary.read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Downloaded file checksum mismatch: {path.name}")
            temporary.replace(path);return
        except OSError:
            if attempt==2:raise


def convert_cmeee(source, output):
    """Infer boundaries from entity strings, then use one internal convention."""
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    result={"internal_end":"exclusive","files":{},"official_current_byte_identity_verified":False}
    for split in ("train","dev"):
        path=source/f"CMeEE-V2_{split}.json";data=json.loads(path.read_text())
        counts={"inclusive":0,"exclusive":0}
        for row in data:
            for entity in row["entities"]:
                a,b=entity["start_idx"],entity["end_idx"];text=entity["entity"]
                if row["text"][a:b]==text:counts["exclusive"]+=1
                elif row["text"][a:b+1]==text:
                    counts["inclusive"]+=1;entity["end_idx"]+=1
                else:raise ValueError("Entity offsets do not match the annotated entity string")
        target=output/path.name
        payload=json.dumps(data,ensure_ascii=False)+"\n"
        if target.exists() and target.read_text()!=payload:
            raise ValueError("Refusing to overwrite a different converted dataset")
        target.write_text(payload)
        result["files"][path.name]={"source_sha256":sha256(path),"converted_sha256":sha256(target),
                                   "observed_source_offsets":counts}
    write_json(output/"conversion_manifest.json",result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True)
    args=parser.parse_args();root=Path(args.output)
    manifest={"data_origin":"locked_public_mirrors","official_current_byte_identity_verified":False,
              "tianchi_reference":"https://tianchi.aliyun.com/dataset/95414","files":{}}
    for directory,(repo,revision,files) in HF_SOURCES.items():
        for name,expected in files.items():
            url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
            path=root/directory/name;download(url,path,expected)
            manifest["files"][str(path.relative_to(root))]={"sha256":sha256(path),"url":url}
            print("Verified",directory,name,flush=True)
    archive=root/"archives/CHIP-CDN-paddlenlp.zip"
    url="https://paddlenlp.bj.bcebos.com/datasets/cblue/CHIP-CDN.zip"
    download(url,archive,"e378d6bfe6740aadfb197ca352db3427","md5")
    target=root/"raw/CHIP-CDN";target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            name=Path(entry.filename).name
            if entry.is_dir() or not (name.endswith(".xlsx") or name.startswith("CHIP-CDN_") or name=="README.txt"):
                continue
            if entry.file_size>128*1024*1024:raise ValueError("Oversized archive member")
            path=target/name;data=z.read(entry)
            if path.exists() and path.read_bytes()!=data:raise ValueError("Existing dataset differs")
            path.write_bytes(data)
            manifest["files"][str(path.relative_to(root))]={"sha256":sha256(path),"archive_url":url,
                                                         "archive_md5":"e378d6bfe6740aadfb197ca352db3427"}
    expected={"train":"2940ff04e91f52722f10010e5cbc1f18","dev":"c718cdd36f913deb11a1a0b46de51015",
              "test":"8dbe229a23af30bd7c3c5bdcdf156314"}
    for split,value in expected.items():
        if hashlib.md5((target/f"CHIP-CDN_{split}.json").read_bytes()).hexdigest()!=value:
            raise ValueError("CDN split checksum mismatch")
    manifest["cmeee_conversion"]=convert_cmeee(root/"mirror_cmeee",root/"converted_cmeee")
    write_json(root/"source_manifest.json",manifest)
    print("Locked mirror download and boundary audit complete",flush=True)


if __name__=="__main__":main()
