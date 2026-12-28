"""Package selected six-task model delta with reproducible parts and file hashes."""
import argparse
from pathlib import Path
import zipfile
from cblue_project.data import sha256,write_json
from cblue_project.remaining_tasks import read_records

p=argparse.ArgumentParser()
for key in ['models','reports','output']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
selection=read_records(a.reports/'model_selection.json')
proof=read_records(a.reports/'model_restore_verification.json')
if not proof['all_selected_models_verified']:raise ValueError('Verify all selected models first')
archive=a.output/'cblue_all19_models_20261030.zip'
if archive.exists():raise ValueError('Refusing to replace frozen archive')
files={}
for row in selection['tasks']:
    folder=a.models/row['selected_model']
    selected=[p for p in folder.iterdir() if p.name in ('model.joblib','metadata.json','metrics.json','training_config.json','data_audit.json','history.json','restore_verification.json')]
    if (folder/'checkpoint').exists():selected+=list((folder/'checkpoint').iterdir())
    for path in sorted(selected):
        if path.is_file():
            name='artifacts/alltasks_20261030/'+str(path.relative_to(a.models))
            files[name]={'bytes':path.stat().st_size,'sha256':sha256(path),'source':path}
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for name,row in sorted(files.items()):
        info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,row['source'].read_bytes())
parts=[]
with archive.open('rb') as source:
    i=0
    while block:=source.read(100_000_000):
        i+=1;part=archive.with_name(archive.name+f'.part-{i:03d}')
        if part.exists():raise ValueError('Existing part')
        part.write_bytes(block);parts.append({'filename':part.name,'bytes':len(block),'sha256':sha256(part)})
manifest={'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':sha256(archive),
 'scope':'selected six-task model delta; restore prior releases for the previous thirteen metrics',
 'selected_models':{r['task']:r['selected_model'] for r in selection['tasks']},
 'files':{name:{k:v for k,v in row.items() if k!='source'} for name,row in files.items()},'parts':parts}
write_json(a.output/'all19-models-manifest.json',manifest)
# Stream every archive member and verify the complete delivery without trusting ZIP metadata.
import hashlib
with zipfile.ZipFile(archive) as z:
    for name,row in manifest['files'].items():
        h=hashlib.sha256()
        with z.open(name) as f:
            while block:=f.read(1024*1024):h.update(block)
        if h.hexdigest()!=row['sha256']:raise ValueError('Archive checksum mismatch')
write_json(a.reports/'model_archive_verification.json',{'all_file_hashes_verified':True,
 'archive_sha256':manifest['archive_sha256'],'file_count':len(files),'parts':len(parts)})
print({'archive_bytes':manifest['archive_bytes'],'parts':len(parts),'files':len(files)},flush=True)
