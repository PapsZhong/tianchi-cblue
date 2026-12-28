"""Import the six authenticated official archives with immutable fingerprints."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from cblue_project.data import sha256, write_json

TASKS=('CMeIE-V2','CMedCausal','CHIP-CDEE','KUAKE-IR','MedDG','Text2DT')
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
p.add_argument('--checker-archive',type=Path);a=p.parse_args()
files={};archives={}
locked=json.loads((Path(__file__).resolve().parents[1]/'artifacts/reports/alltasks_20261030/official_data_manifest.json').read_text())
for task in TASKS:
    source=a.data/'archives'/(task+'.zip')
    archives[source.name]={'bytes':source.stat().st_size,'sha256':sha256(source)}
    if archives[source.name]['sha256']!=locked['archives'][source.name]['sha256']:
        raise ValueError('Archive differs from locked official version: '+source.name)
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            if item.is_dir():continue
            parts=Path(item.filename).parts
            if len(parts)!=2 or parts[0]!=task or parts[1] in ('.','..'):raise ValueError('Unsafe archive member')
            target=a.data/'raw'/task/parts[1];target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and sha256(target)!=__import__('hashlib').sha256(z.read(item)).hexdigest():
                raise ValueError('Existing official file changed')
            if not target.exists():target.write_bytes(z.read(item))
            files[str(target.relative_to(a.data))]={'sha256':sha256(target),'bytes':target.stat().st_size}
write_json(a.data/'source_manifest.json',{'data_origin':'authenticated_tianchi_download',
 'dataset':'https://tianchi.aliyun.com/dataset/95414','archives':archives,'files':files})
with zipfile.ZipFile(a.data/'raw/Text2DT/Text2DT_eval.zip') as evaluation:
    destination=a.data/'raw/Text2DT/evaluation';destination.mkdir(exist_ok=True)
    for name in evaluation.namelist():
        if Path(name).name!=name:raise ValueError('Unsafe evaluation archive member')
        (destination/name).write_bytes(evaluation.read(name))
checker_archive=a.checker_archive or a.data/'archives/format_checker_20230510.zip'
if not checker_archive.exists():
    checker_archive=a.data.parent/'top10_20261029/tianchi_official_archives/format_checker_20230510.zip'
if not checker_archive.exists():raise FileNotFoundError('Download official format_checker_20230510.zip or pass --checker-archive')
if sha256(checker_archive)!='a526b8614bbc429d04942571ebbc8872c5f4fa72d0a27f83f4dd0e06c79f6275':
    raise ValueError('Checker archive differs from locked official version')
local_checker=a.data/'archives/format_checker_20230510.zip'
if checker_archive.resolve()!=local_checker.resolve():
    if local_checker.exists() and sha256(local_checker)!=sha256(checker_archive):raise ValueError('Existing checker archive changed')
    if not local_checker.exists():shutil.copy2(checker_archive,local_checker)
with zipfile.ZipFile(checker_archive) as z:
    destination=a.data/'official_checkers';destination.mkdir(exist_ok=True)
    for name in z.namelist():
        if name.endswith('.py'):
            if Path(name).name!=name:raise ValueError('Unsafe checker archive member')
            (destination/name).write_bytes(z.read(name))
print({'archives':len(archives),'files':len(files),'all_hashes_locked':True})
