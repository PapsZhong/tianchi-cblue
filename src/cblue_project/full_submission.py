"""Validate the remaining six tasks and preserve the evaluated 13 metrics."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from .data import sha256,write_json
from .remaining_tasks import read_records,valid_tree
from .medical_retrieval import read_tsv

SPECS={
 'cmeie':('CMeIE-V2_test.jsonl',91,'format_checker_CMeIE.py','CMeIE-V2'),
 'causal':('CMedCausal_test.json',92,'format_checker_CMedCausal.py','CMedCausal'),
 'cdee':('CHIP-CDEE_test.json',93,'format_checker_CDEE.py','CHIP-CDEE'),
 'ir':('KUAKE-IR_test.tsv',95,'format_checker_IR.py','KUAKE-IR'),
 'meddg':('MedDG_test.json',102,'format_checker_MedDG.py','MedDG'),
 'text2dt':('Text2DT_test.json',108,'format_checker_Text2DT.py','Text2DT'),
}
OLD_SHA='b96b35a49cb886b0eb0750b6b7a311a32d0960102e41036dc36f2987271313f5'
RELATIONS={'临床表现','治疗药物','用法用量','治疗方案','禁用药物','基本情况'}


def validate_causal(text,relation,nested=False):
    if not isinstance(relation,dict) or relation.get('relation') not in (1,2,3):raise ValueError('Unknown causal type')
    head=relation['head'];tail=relation['tail']
    mentions=[head]
    if relation['relation']==2:
        if tail.get('type')!='relation' or tail['relation'] not in (1,3):raise ValueError('Invalid conditional relation')
        validate_causal(text,tail,True)
    else:
        if not nested and tail.get('type')!='mention':raise ValueError('Invalid causal tail type')
        mentions.append(tail)
    for m in mentions:
        a,b=m['start_idx'],m['end_idx']
        if type(a)!=int or type(b)!=int or not 0<=a<b<=len(text):raise ValueError('Causal boundary outside source')
        if text[a:b]!=m['mention']:raise ValueError('Causal mention does not match source')


def validate_remaining(task,source,prediction,corpus_ids=None):
    source,prediction=Path(source),Path(prediction)
    if prediction.name!=SPECS[task][0]:raise ValueError('Wrong prediction filename')
    if task=='ir':
        raw=read_tsv(source);rows=read_tsv(prediction)
        if [r[0] for r in raw]!=[r[0] for r in rows]:raise ValueError('Search query IDs/order changed')
        for qid,candidates in rows:
            ids=candidates.split(',')
            if len(ids)!=10 or len(set(ids))!=10:raise ValueError('Search needs ten distinct document IDs')
            if corpus_ids is None or not set(ids)<=corpus_ids:raise ValueError('Unknown search document ID')
    else:
        raw=read_records(source);rows=read_records(prediction)
        if not isinstance(rows,list) or len(rows)!=len(raw):raise ValueError('Wrong prediction count')
        for x,y in zip(raw,rows):
            if task in ('cmeie','causal','text2dt') and x['text']!=y.get('text'):raise ValueError('Source text/order changed')
            if task in ('cdee','meddg') and x['id']!=y.get('id'):raise ValueError('Source IDs/order changed')
            if task=='meddg' and (not isinstance(y.get('output'),str) or not y['output'].strip()):raise ValueError('Empty dialogue response')
            elif task=='causal':
                for r in y['relation_of_mention']:validate_causal(x['text'],r)
                if len({json.dumps(r,sort_keys=True,ensure_ascii=False) for r in y['relation_of_mention']})!=len(y['relation_of_mention']):raise ValueError('Duplicate causal relation')
            elif task=='cmeie':
                for spo in y['spo_list']:
                    if spo['subject'] not in x['text'] or spo['object']['@value'] not in x['text']:raise ValueError('Relation mentions not grounded in source')
            elif task=='cdee':
                if not isinstance(y.get('event'),list):raise ValueError('Missing events')
                if any(not e['core_name'] for e in y['event']):raise ValueError('Empty event core')
            elif task=='text2dt':
                if not valid_tree(y['tree']):raise ValueError('Invalid full binary decision tree')
                for node in y['tree']:
                    if node['logical_rel'] not in ('and','or','null'):raise ValueError('Unknown logical connective')
                    for triple in node['triples']:
                        if len(triple)!=3 or triple[1] not in RELATIONS or any(not isinstance(s,str) or not s for s in triple):raise ValueError('Invalid decision triple')
    return {'task':task,'filename':prediction.name,'task_id':SPECS[task][1],'count':len(rows),
            'source_sha256':sha256(source),'prediction_sha256':sha256(prediction)}


def package_full(data,predictions,baseline,output,reports):
    data,predictions,baseline,output,reports=map(Path,(data,predictions,baseline,output,reports))
    if sha256(baseline)!=OLD_SHA:raise ValueError('Wrong evaluated baseline archive')
    manifest=read_records(data/'source_manifest.json')
    for name,entry in manifest['files'].items():
        if sha256(data/name)!=entry['sha256']:raise ValueError('Official source changed: '+name)
    checkers=data/'official_checkers';checks=[]
    checker_archive=data/'archives/format_checker_20230510.zip'
    if not checker_archive.exists():
        checker_archive=data.parent/'top10_20261029/tianchi_official_archives/format_checker_20230510.zip'
    with zipfile.ZipFile(checker_archive) as official:
        for name in ['format_checker.py',*[v[2] for v in SPECS.values()]]:
            if official.read(name)!=(checkers/name).read_bytes():
                raise ValueError('Official checker source changed: '+name)
    for task,(filename,tid,script,folder) in SPECS.items():
        source=data/'raw'/folder/filename
        corpus_ids={a for a,b in read_tsv(data/'raw/KUAKE-IR/corpus.tsv')} if task=='ir' else None
        row=validate_remaining(task,source,predictions/filename,corpus_ids)
        proc=subprocess.run([sys.executable,str((checkers/script).resolve()),str(source.resolve()),filename],
                            cwd=predictions.resolve(),capture_output=True,text=True,timeout=90)
        if proc.returncode or 'Format Check Success!' not in proc.stdout:raise ValueError('Official checker failed '+task+': '+proc.stdout[-500:]+proc.stderr[-500:])
        row.update(official_checker_passed=True,checker_sha256=sha256(checkers/script))
        checks.append(row)
    with zipfile.ZipFile(baseline) as z:payload={n:z.read(n) for n in z.namelist()}
    if len(payload)!=12:raise ValueError('Expected evaluated twelve-file archive')
    for row in checks:
        name=row['filename']
        if name in payload:raise ValueError('Would replace an evaluated prediction')
        payload[name]=(predictions/name).read_bytes()
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,contents in sorted(payload.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,contents)
    with zipfile.ZipFile(output) as z,zipfile.ZipFile(baseline) as old:
        if z.testzip() is not None:raise ValueError('ZIP failed integrity check')
        unchanged=all(z.read(n)==old.read(n) for n in old.namelist())
    if len(payload)!=18 or output.stat().st_size>100*1024*1024:raise ValueError('Invalid full archive size/count')
    report={'status':'prepared_not_submitted','baseline_job_id':50293,'baseline_13_metrics_byte_identical':unchanged,
            'baseline_archive_sha256':OLD_SHA,'archive_sha256':sha256(output),'archive_bytes':output.stat().st_size,
            'filename':output.name,'task_ids':list(range(90,109)),'metric_count':19,'file_count':18,
            'checks':checks,'source_manifest_sha256':sha256(data/'source_manifest.json'),
            'official_checker_archive_sha256':sha256(checker_archive)}
    write_json(reports/'submission_manifest.json',report)
    return report
