"""Choose a source for each report field and verify the full report on held-out dialogues."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import joblib
import numpy as np
from rouge import Rouge
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cblue_project.data import write_json
from cblue_project.expansion_data import read_json
from cblue_project.report_retrieval import FIELDS, score_report
from cblue_project.seq2seq_model import generate
from train_seq2seq_tasks import dialog_source, parse_report


def score_fields(pairs):
    metric=Rouge()
    result=[]
    for pred,refs in pairs:
        scores=[metric.get_scores(' '.join('#'+pred),' '.join('#'+ref))[0] for ref in refs]
        result.append(np.mean([s[k]['f'] for s in scores for k in ('rouge-1','rouge-2','rouge-l')]))
    return np.mean(result)


def combine(generated, retrieved, field_policy):
    fallback={'既往史':'不详。','辅助检查':'暂缺。'}
    result={}
    for did,raw in generated.items():
        normalized=raw.translate(str.maketrans({',':'，',';':'；','?':'？'}))
        fields=parse_report(normalized)
        result[did]={}
        for name in FIELDS:
            value=fields[name]
            if value and value[-1] not in '。！？':
                value+='。'
            if field_policy[name]=='retrieve':
                value=retrieved[did][name]
            elif not value:
                value=fallback.get(name,retrieved[did][name])
            result[did][name]=value
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','t5','retriever','base-zip','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    dev=read_json(args.source/'IMCS-V2_dev.json')
    dev_keys=sorted(dev)
    stored=read_json(args.t5/'dev_raw_predictions.json')
    raw=dict(zip(dev_keys,stored,strict=True))
    retriever=joblib.load(args.retriever/'retriever.joblib')
    mode=read_json(args.retriever/'metadata.json')['mode']
    retrieved=retriever.predict(dev,mode)
    if retrieved!=read_json(args.retriever/'dev_predictions.json'):
        print('Using fresh text-only predictions on the official dev inputs.',flush=True)
    all_generated=combine(raw,retrieved,{name:'generate' for name in FIELDS})
    order=sorted(dev,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    tune,hold=order[::2],order[1::2]
    policies={}; field_scores={}
    for name in FIELDS:
        options={}
        for kind,rows in [('retrieve',retrieved),('generate',all_generated)]:
            options[kind]=score_fields([(rows[k][name],[ref[name] for ref in dev[k]['report']]) for k in tune])
        policies[name]=max(options,key=options.get)
        field_scores[name]=options
    blended=combine(raw,retrieved,policies)
    with ProcessPoolExecutor(max_workers=4) as pool:
        def evaluate(pred):
            values=np.asarray(list(pool.map(score_report,[(pred[k],dev[k]['report']) for k in order],chunksize=12)))
            return {'full':float(values.mean()),'holdout':float(values[1::2].mean())}
        base=evaluate(retrieved);candidate=evaluate(blended)
    accepted=candidate['holdout']>base['holdout'] and candidate['full']>base['full']
    evidence={'tune_dialogues':len(tune),'holdout_dialogues':len(hold),'field_scores_tune':field_scores,
              'selected':policies,'baseline':base,'candidate':candidate,'accepted':accepted}
    write_json(args.output/'mrg_metrics.json',evidence);print(evidence,flush=True)
    if not accepted:
        return
    test=read_json(args.source/'IMCS-V2_test.json')
    with zipfile.ZipFile(args.base_zip) as z:
        old=json.loads(z.read('IMCS-V2-MRG_test.json'))
    assert retriever.predict(test,mode)==old
    model=AutoModelForSeq2SeqLM.from_pretrained(args.t5/'checkpoint').cuda().eval()
    tok=AutoTokenizer.from_pretrained(args.t5/'checkpoint');meta=read_json(args.t5/'metadata.json')
    def decode(dialogs,keys):
        return generate(model,tok,[dialog_source(dialogs[k]) for k in keys],'cuda',meta['max_target'],meta['num_beams'],16)
    if decode(dev,dev_keys[:16])!=stored[:16]:
        raise ValueError('Cold dev decode mismatch')
    keys=sorted(test)
    test_raw=dict(zip(keys,decode(test,keys),strict=True))
    write_json(args.output/'IMCS-V2-MRG_test.json',combine(test_raw,old,policies))


if __name__=='__main__':
    main()
