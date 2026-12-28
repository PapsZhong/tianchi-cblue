"""Fit and select reproducible baselines for remaining CBLUE3 tasks on official dev."""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import time

import joblib
import numpy as np
from cblue_project.data import sha256,write_json
from cblue_project.remaining_tasks import (read_records,dump_records,canonical,set_f1,
    RelationLexicon,relation_keys,StructuredRetriever,EventLexicon)
from cblue_project.medical_retrieval import DialogueRetriever,CorpusRetriever,read_tsv,mrr

SPECS={'cmeie':('CMeIE-V2','jsonl'),'causal':('CMedCausal','json'),
       'cdee':('CHIP-CDEE','json'),'text2dt':('Text2DT','json'),'meddg':('MedDG','json'),
       'ir':('KUAKE-IR','tsv')}


def causal_key(relation):
    h=relation['head'];r=relation['relation']
    head=(h['mention'],h['start_idx'],h['end_idx'])
    if r==2:tail=causal_key(relation['tail'])
    else:
        t=relation['tail'];tail=(t['mention'],t['start_idx'],t['end_idx'])
    return head,r,tail


def event_key(event):
    return (event['core_name'],event['tendency'],tuple(sorted(set(event['character']))),
            tuple(sorted(set(event['anatomy_list']))))


def get_metric(task,pred,gold,source):
    if task=='cmeie':return set_f1([relation_keys(r) for r in pred],[relation_keys(r) for r in gold])
    if task=='causal':return set_f1([[causal_key(s) for s in r['relation_of_mention']] for r in pred],
                                  [[causal_key(s) for s in r['relation_of_mention']] for r in gold])
    if task=='cdee':return set_f1([[event_key(s) for s in r['event']] for r in pred],
                                [[event_key(s) for s in r['event']] for r in gold])
    if task=='text2dt':
        folder=source/'evaluation';sys.path.insert(0,str(folder.resolve()))
        from Text2DT_eval import compute_score
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):compute_score(copy.deepcopy(gold),copy.deepcopy(pred))
        text=stream.getvalue()
        score=float(re.search(r'Final score \(tree level score\):\s+([\d.eE+-]+)',text).group(1))
        return {'tree_level_score':score,'official_script_output':text.strip()}
    if task=='meddg':
        spec=importlib.util.spec_from_file_location('official_meddg',source/'evaluate.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        f1,bleu=module.clac_sentence_metric([r['output'].strip() for r in gold],[r['output'].strip() for r in pred])
        return {'entity_f1':f1,'bleu_average':bleu,'average':(f1+bleu)/2}
    raise ValueError(task)


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=SPECS,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--map-subject',action='store_true')
    a=p.parse_args();task=a.task;name,ext=SPECS[task];source=a.data/'raw'/name
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'model.joblib').exists():raise ValueError('Use a new output directory')
    started=time.time();audit={'task':task,'data_origin':'authenticated_tianchi_download',
        'fit_split':'train','selection_split':'dev','test_labels_used':False,
        'source_manifest_sha256':sha256(a.data/'source_manifest.json'),
        'source_files':{f.name:sha256(f) for f in source.iterdir() if f.is_file()}}
    write_json(a.output/'data_audit.json',audit)
    choices=[];cached={}
    if task=='ir':
        corpus=read_tsv(source/'corpus.tsv');train=read_tsv(source/'KUAKE-IR_train_query.txt')
        labels=read_tsv(source/'KUAKE-IR_train.tsv');dev=read_tsv(source/'KUAKE-IR_dev_query.txt')
        gold=read_tsv(source/'KUAKE-IR_dev.tsv');test=read_tsv(source/'KUAKE-IR_test.query.txt')
        print({'stage':'fit_ir','corpus':len(corpus),'train_queries':len(train)},flush=True)
        model=CorpusRetriever(corpus,train,labels)
        for weight in (0.,.65,1.):
            pred=model.predict(dev,weight);score=mrr(pred,gold)
            choices.append({'train_weight':weight,'mrr_at_10':score});cached[weight]=pred
            print(choices[-1],flush=True)
        best=max(choices,key=lambda x:x['mrr_at_10']);pred=model.predict(test,best['train_weight'])
        prediction=a.output/(name+'_test.tsv')
        prediction.write_text(''.join(q+'\t'+','.join(ids)+'\n' for q,ids in pred),encoding='utf-8')
        (a.output/'dev_predictions.tsv').write_text(''.join(q+'\t'+','.join(ids)+'\n' for q,ids in cached[best['train_weight']]))
        audit.update(corpus_count=len(corpus),train_count=len(train),dev_count=len(dev),test_count=len(test),
                     idf_corpus='organizer-provided retrieval corpus; query index fits train queries only')
    else:
        train=read_records(source/f'{name}_train.{ext}');dev=read_records(source/f'{name}_dev.{ext}')
        test=read_records(source/f'{name}_test.{ext}')
        audit.update(train_count=len(train),dev_count=len(dev),test_count=len(test))
        print({'stage':'fit','task':task,'train':len(train),'dev':len(dev),'test':len(test)},flush=True)
        if task=='cmeie':
            model=RelationLexicon().fit(train)
            params=[{'threshold':x} for x in (-.5,0.,.5,1.)];metric='micro_f1'
        elif task=='cdee':
            model=EventLexicon(train);params=[{'longest':True},{'longest':False}];metric='micro_f1'
        elif task in ('causal','text2dt'):
            model=StructuredRetriever(train,task,map_subject=a.map_subject)
            params=[{'k':x} for x in (1,3,5)] if task=='causal' else [{'k':1}]
            metric='micro_f1' if task=='causal' else 'tree_level_score'
        else:
            model=DialogueRetriever(train);params=[{'recent_weight':x} for x in (0.,.35,.65)];metric='average'
            audit['response_examples']=len(model.examples)
        for param in params:
            pred=model.predict(dev,**param);m=get_metric(task,pred,dev,source)
            choice={**param,**m};choices.append(choice);cached[canonical(param)]=pred
            print(choice,flush=True)
        best=max(choices,key=lambda x:x[metric]);selected={k:best[k] for k in params[0]}
        pred=model.predict(test,**selected)
        prediction=a.output/f'{name}_test.{ext}'
        dump_records(prediction,pred,jsonl=ext=='jsonl')
        dump_records(a.output/'dev_predictions.json',cached[canonical(selected)])
    joblib.dump(model,a.output/'model.joblib',compress=3)
    write_json(a.output/'data_audit.json',audit)
    write_json(a.output/'metadata.json',{'task':task,'model_type':type(model).__name__,
        'fit_split':'train','selection_split':'dev','selected':best,'prediction_sha256':sha256(prediction),
        'model_sha256':sha256(a.output/'model.joblib'),'duration_seconds':time.time()-started})
    write_json(a.output/'metrics.json',{'task':task,'evaluation_split':'dev','selected':best,
        'candidates':choices,'metric_note':'CMeIE and CMedCausal exact relation micro F1; CDEE strict complete-event micro F1. Text2DT and MedDG use official archive evaluation scripts.',
        'duration_seconds':time.time()-started})
    print({'task':task,'completed':True,'selected':best,'seconds':time.time()-started},flush=True)

if __name__=='__main__':main()
