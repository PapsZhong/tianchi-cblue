"""Build the November 19 multi-task submission from the evaluated v13 archive."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cblue_project.data import sha256, write_json
from cblue_project.expanded_submission import validate_expansion
from cblue_project.full_submission import validate_remaining


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    args=parser.parse_args()
    project=args.project.resolve()
    data=project/'data'
    folder=project/'artifacts/rank2_20261119'
    report=project/'artifacts/reports/rank2_20261119'
    manifest=json.loads((project/'artifacts/reports/iteration_20261119/submission_manifest.json').read_text())
    base=project/'submissions'/manifest['filename']
    if sha256(base)!=manifest['archive_sha256']:
        raise ValueError('v13 base archive digest mismatch')
    files={}
    checks=[]
    official_imcs=data/'top10_official_20261030'
    for task in ('sr','mrg','ir'):
        evidence=json.loads((folder/(task+'_metrics.json')).read_text())
        if task=='ir' and evidence['paired_95_interval'][0]<=0:
            continue
        if task!='ir' and not evidence['accepted']:
            continue
        if task=='ir':
            name='KUAKE-IR_test.tsv'
            raw=data/'alltasks_20261030/raw/KUAKE-IR'
            template=(raw/name).read_bytes()
            with (raw/'corpus.tsv').open(encoding='utf-8-sig') as stream:
                corpus={line.split('\t',1)[0].strip() for line in stream if line.strip()}
            entry=validate_remaining(task,raw/name,folder/name,corpus)
            checker=data/'alltasks_20261030/official_checkers/format_checker_IR.py'
        else:
            prefix='IMCS-V2-'+task.upper()
            name=prefix+'_test.json'
            with zipfile.ZipFile(data/'top10_20261029/tianchi_official_archives'/(prefix+'.zip')) as arc:
                template=arc.read(prefix+'/'+name)
            entry=validate_expansion(task,folder/name,official_imcs)
            checker=official_imcs/'official_checkers'/('format_checker_IMCS_V2_'+task.upper()+'.py')
        with tempfile.TemporaryDirectory() as tmp:
            reference=Path(tmp)/name
            reference.write_bytes(template)
            proc=subprocess.run([sys.executable,str(checker),str(reference),name],cwd=folder,capture_output=True,text=True,check=True)
            if 'Format Check Success!' not in proc.stdout:
                raise ValueError('Official checker did not finish successfully')
        files[name]=(folder/name).read_bytes()
        checks.append({**entry,'checker_sha256':sha256(checker),'official_checker_passed':True})
    if not files:
        raise ValueError('No validated improvements')
    out=project/'submissions/cblue3_v14_imcs_bge_20261119.zip'
    with zipfile.ZipFile(base) as src, zipfile.ZipFile(out,'w') as dst:
        assert set(files)<=set(src.namelist()) and len(set(src.namelist()))==len(src.namelist())==18
        for item in src.infolist():
            dst.writestr(item, files[item.filename] if item.filename in files else src.read(item))
    with zipfile.ZipFile(base) as src, zipfile.ZipFile(out) as dst:
        assert dst.testzip() is None
        changed=[name for name in src.namelist() if src.read(name)!=dst.read(name)]
        assert set(changed)==set(files)
    result={'organization':'Haopeng','model':'MacBERT-Qwen3-v14-IMCS-BGE','base_job':50352,
            'base_archive_sha256':manifest['archive_sha256'],'task_ids':manifest['task_ids'],
            'filename':out.name,'archive_sha256':sha256(out),'changed_files':changed,
            'identical_files':18-len(changed),'checks':checks}
    write_json(report/'submission_manifest.json',result)
    print(out.name, result['archive_sha256'], changed)


if __name__=='__main__':
    main()
