"""Normalize predicted symptom spans and classify their assertion state from turn context."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
import zipfile

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cblue_project.data import write_json
from cblue_project.expansion_data import bio_spans, read_json, sentence_symptoms
from cblue_project.span_model import flat_spans
from cblue_project.symptom_model import map_f1, symptom_predictions

PRIORITY = {'2': 0, '0': 1, '1': 2}


def grams(text, prefix, width):
    return {prefix+text[i:i+n]: 1 for n in range(1, width+1) for i in range(len(text)-n+1)}


def key(text):
    return unicodedata.normalize('NFKC',text).lower().strip()


def state_features(turns, i, a, b, norm):
    s = turns[i]['sentence']
    before, after = s[:a], s[b:]
    features = {'norm='+norm:1, 'speaker='+turns[i]['speaker']:1}
    for text, prefix, width in [(s,'turn=',3),(before[-12:],'left=',3),(after[:12],'right=',3),
                               (before[-4:]+'@'+after[:4],'near=',3)]:
        features.update(grams(text, prefix, width))
    if i:
        features.update(grams(turns[i-1]['sentence'][-32:],'prev=',2))
    if i+1 < len(turns):
        features.update(grams(turns[i+1]['sentence'][:32],'next=',2))
    return features


def train(dialogues):
    aliases = defaultdict(Counter)
    features, labels = [], []
    for dialogue in dialogues.values():
        turns = dialogue['dialogue']
        for i, turn in enumerate(turns):
            spans = [(a,b) for a,b,t in bio_spans(turn['sentence'],turn['BIO_label']) if t=='Symptom']
            for (a,b), norm, state in zip(spans,turn['symptom_norm'],turn['symptom_type'],strict=True):
                if not norm:
                    continue
                aliases[key(turn['sentence'][a:b])][norm] += 1
                features.append(state_features(turns,i,a,b,norm))
                labels.append(state)
    def classifier():
        return make_pipeline(DictVectorizer(), LinearSVC(C=0.35, dual=True, max_iter=2500, random_state=42))
    normalizer = classifier().fit([grams(s,'m=',3) for s in aliases], [v.most_common(1)[0][0] for v in aliases.values()])
    assertion = classifier().fit(features, labels)
    return {s:v.most_common(1)[0][0] for s,v in aliases.items()}, normalizer, assertion


def map_spans(dialogues, spans_by_id, trained):
    aliases, normalizer, assertion = trained
    mentions = []
    for did, dialogue in dialogues.items():
        turns = dialogue['dialogue']
        for i, turn in enumerate(turns):
            sid = str(turn['sentence_id'])
            for a,b in spans_by_id[did,sid]:
                mentions.append((did,i,sid,a,b,key(turn['sentence'][a:b])))
    surfaces = sorted({item[-1] for item in mentions} - aliases.keys())
    inferred = dict(zip(surfaces, normalizer.predict([grams(s,'m=',3) for s in surfaces]))) if surfaces else {}
    normalized = {**inferred, **aliases}
    features = [state_features(dialogues[did]['dialogue'],i,a,b,normalized[s]) for did,i,sid,a,b,s in mentions]
    states = assertion.predict(features)
    result = defaultdict(dict)
    for (did,i,sid,a,b,s), state in zip(mentions, states, strict=True):
        norm = normalized[s]
        old = result[did,sid].get(norm)
        if old is None or PRIORITY[state] > PRIORITY[old]:
            result[did,sid][norm] = str(state)
    return result


def assemble(dialogues, baseline, extracted, policy):
    result = {}
    for did, dialogue in dialogues.items():
        glob = {}
        result[did] = {'global':glob}
        for turn in dialogue['dialogue']:
            sid = str(turn['sentence_id'])
            ner = extracted.get((did,sid),{})
            old = baseline[did][sid]
            if policy=='union':
                local = {**old, **ner}
            elif policy=='fallback':
                local = ner or old
            else:
                local = ner
            result[did][sid] = local
            for norm,state in local.items():
                if PRIORITY[state] > PRIORITY.get(glob.get(norm), -1):
                    glob[norm] = state
    return result


def scores(dialogues, predictions, ids):
    local_gold,local_pred,global_gold,global_pred = [],[],[],[]
    for did in ids:
        d=dialogues[did]
        global_gold.append(d['implicit_info']['Symptom'])
        global_pred.append(predictions[did]['global'])
        for turn in d['dialogue']:
            local_gold.append(sentence_symptoms(turn))
            local_pred.append(predictions[did][str(turn['sentence_id'])])
    return {k:map_f1(g,p)['micro_f1'] for k,g,p in [('utterance',local_gold,local_pred),('dialogue',global_gold,global_pred)]}


def split_ids(ids):
    return sorted(ids,key=lambda s:hashlib.sha256(s.encode()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','models','base-zip','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--load-trained',type=Path,help='Reuse the released symptom classifiers')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    dev=read_json(args.source/'IMCS-V2_dev.json')
    trained=(joblib.load(args.load_trained) if args.load_trained
             else train(read_json(args.source/'IMCS-V2_train.json')))
    sr=args.models/'symptom_seed42'
    meta=read_json(sr/'metadata.json')
    logits=np.load(sr/'dev_logits.npz')['logits']
    assert meta['global_threshold']==meta['local_threshold'] and meta['global_mode']=='priority'
    labels=symptom_predictions(logits,meta['norms'],meta['local_threshold'])
    ids=[(did,str(s['sentence_id'])) for did,d in dev.items() for s in d['dialogue']]
    baseline={did:{} for did in dev}
    for (did,sid),labels_i in zip(ids,labels,strict=True):
        baseline[did][sid]=labels_i
    baseline=assemble(dev,baseline,{},'union')
    raw_spans=read_json(args.models/'imcs_ner_seed42/dev_predictions.json')
    spans={k:[(a,b) for a,b,t in flat_spans({(a,b,t):v for a,b,t,v in r}) if t=='Symptom']
           for k,r in zip(ids,raw_spans,strict=True)}
    extracted=map_spans(dev,spans,trained)
    order=split_ids(dev);tune,hold=order[::2],order[1::2]
    policies=['span_only','fallback','union']
    variants={p:assemble(dev,baseline,extracted,p) for p in policies}
    tune_scores={p:scores(dev,pred,tune) for p,pred in variants.items()}
    best=max(policies,key=lambda p:sum(tune_scores[p].values()))
    base_full=scores(dev,baseline,dev)
    for k in base_full:
        if abs(base_full[k]-meta[k]['micro_f1'])>1e-8:
            raise ValueError('Baseline development F1 mismatch')
    base_hold=scores(dev,baseline,hold); cand_hold=scores(dev,variants[best],hold)
    cand_full=scores(dev,variants[best],dev)
    accepted=all(cand_hold[k]>base_hold[k] and cand_full[k]>base_full[k] for k in base_full)
    evidence={'tune_dialogues':len(tune),'holdout_dialogues':len(hold),'policies_tune':tune_scores,
              'selected':best,'baseline_holdout':base_hold,'candidate_holdout':cand_hold,
              'baseline_dev':base_full,'candidate_dev':cand_full,'accepted':accepted}
    write_json(args.output/'sr_metrics.json',evidence)
    print(evidence,flush=True)
    if not accepted:
        return
    model_path=args.load_trained or args.output/'symptom_models.joblib'
    if not args.load_trained:
        joblib.dump(trained,model_path,compress=3)
    test=read_json(args.source/'IMCS-V2_test.json')
    with zipfile.ZipFile(args.base_zip) as z:
        old=json.loads(z.read('IMCS-V2-SR_test.json'))
        ner=json.loads(z.read('IMCS-V2-NER_test.json'))
    spans={(did,str(s['sentence_id'])):[(a,b) for a,b,t in bio_spans(s['sentence'],ner[did][str(s['sentence_id'])]) if t=='Symptom']
           for did,d in test.items() for s in d['dialogue']}
    write_json(args.output/'IMCS-V2-SR_test.json', assemble(test,old,map_spans(test,spans,joblib.load(model_path)),best))


if __name__=='__main__':
    main()
