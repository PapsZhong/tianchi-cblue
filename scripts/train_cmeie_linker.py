"""Train a MacBERT GPLinker on official CMeIE-V2 relation annotations."""
import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup
from safetensors.torch import save_file,load_file

from cblue_project.causal_linker import LinkModel,prepare,batch,score_edges
from cblue_project.span_model import encode_windows,multilabel_loss
from cblue_project.remaining_tasks import read_records,dump_records,relation_keys,set_f1,canonical
from cblue_project.data import write_json,sha256


def make_rows(rows,labels):
    result=[]
    for row in rows:
        links=set();text=row['text']
        for spo in row.get('spo_list',[]):
            subject,obj=spo['subject'],spo['object']['@value']
            a,c=text.find(subject),text.find(obj)
            if a>=0 and c>=0 and subject and obj:
                links.add(((a,a+len(subject)),(c,c+len(obj)),labels.index(spo['predicate'])))
        result.append({**row,'_edges':sorted(links)})
    return result


def decode(rows,scores,labels,types,threshold):
    predictions=[]
    for row,scored in zip(rows,scores):
        text=row['text'];out={}
        for ((a,b),(c,d),kind),value in sorted(scored.items()):
            if value<=threshold:continue
            label=labels[kind]
            spo={'subject':text[a:b],'predicate':label,'object':{'@value':text[c:d]},**types[label]}
            out[canonical(spo)]=spo
        predictions.append({'text':text,'spo_list':list(out.values())})
    return predictions


def metric(pred,gold):return set_f1([relation_keys(r) for r in pred],[relation_keys(r) for r in gold])


def main():
    p=argparse.ArgumentParser()
    for key in ['source','base','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=12);a=p.parse_args()
    if (a.output/'checkpoint').exists():raise ValueError('Use a new output')
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.24)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    device='cuda';started=time.time()
    train=read_records(a.source/'CMeIE-V2_train.jsonl');dev=read_records(a.source/'CMeIE-V2_dev.jsonl')
    labels=sorted({s['predicate'] for r in train for s in r['spo_list']})
    from collections import Counter,defaultdict
    counts=defaultdict(Counter)
    for row in train:
        for spo in row['spo_list']:
            counts[spo['predicate']][canonical({k:spo[k] for k in ('subject_type','object_type')})]+=1
    types={k:__import__('json').loads(v.most_common(1)[0][0]) for k,v in counts.items()}
    train=make_rows(train,labels);dev=make_rows(dev,labels)
    tokenizer=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    model=LinkModel(AutoModel.from_pretrained(a.base,local_files_only=True),len(labels)).to(device)
    windows=prepare(train,a.max_length);encoded=encode_windows(tokenizer,windows,a.max_length)
    optim=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    steps=a.epochs*math.ceil(len(windows)/a.batch_size)
    scheduler=get_linear_schedule_with_warmup(optim,max(1,int(steps*.1)),steps)
    best=-1.;history=[];best_epoch=0
    print({'windows':len(windows),'relations':len(labels),'epochs':a.epochs},flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();order=np.random.permutation(len(windows));losses=[]
        for i in range(0,len(order),a.batch_size):
            inputs,valid,gold=batch(tokenizer,encoded,windows,order[i:i+a.batch_size].tolist(),device,True,len(labels))
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=multilabel_loss(model(inputs,valid),gold)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step();scheduler.step();losses.append(float(loss.detach()))
            if i and i%(a.batch_size*500)==0:print({'epoch':epoch,'windows_done':i,'seconds':time.time()-started},flush=True)
        scored=score_edges(model,tokenizer,dev,a.max_length,a.batch_size,device)
        choices=[{'threshold':t,**metric(decode(dev,scored,labels,types,t),dev)} for t in (-.5,0.,.5,1.)]
        chosen=max(choices,key=lambda x:x['micro_f1'])
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'seconds':time.time()-started,**chosen})
        print(history[-1],flush=True);write_json(a.output/'history.json',history)
        if chosen['micro_f1']>best:
            best=chosen['micro_f1'];best_epoch=epoch;checkpoint=a.output/'checkpoint';checkpoint.mkdir(exist_ok=True)
            model.encoder.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.projection.state_dict().items()},str(checkpoint/'link_head.safetensors'))
            write_json(a.output/'metadata.json',{'model_type':'macbert_gplinker_cmeie','labels':labels,'types':types,
                'max_length':a.max_length,'epoch':epoch,'selected':chosen,'fit_split':'train','selection_split':'dev'})
            write_json(a.output/'metrics.json',{'evaluation_split':'dev','epoch':epoch,'selected':chosen,'candidates':choices})
            dump_records(a.output/'dev_predictions.json',decode(dev,scored,labels,types,chosen['threshold']))
    write_json(a.output/'data_audit.json',{'data_origin':'authenticated_tianchi_download','fit_split':'train',
        'train_sha256':sha256(a.source/'CMeIE-V2_train.jsonl'),'dev_sha256':sha256(a.source/'CMeIE-V2_dev.jsonl'),
        'test_sha256':sha256(a.source/'CMeIE-V2_test.jsonl'),'train_count':len(train),'dev_count':len(dev),'test_labels_used':False})
    write_json(a.output/'training_config.json',{'epochs':a.epochs,'actual_epochs':epoch,'best_epoch':best_epoch,
        'seed':42,'max_length':a.max_length,'batch_size':a.batch_size,'learning_rate':3e-5,'base_model_sha256':sha256(next(p for p in (a.base/'pytorch_model.bin',a.base/'model.safetensors') if p.exists()))})
    del model,optim
    torch.cuda.empty_cache()
    model=LinkModel(AutoModel.from_pretrained(a.output/'checkpoint',local_files_only=True),len(labels)).to(device)
    model.projection.load_state_dict(load_file(str(a.output/'checkpoint/link_head.safetensors')))
    meta=read_records(a.output/'metadata.json');t=meta['selected']['threshold']
    restored=decode(dev,score_edges(model,tokenizer,dev,a.max_length,a.batch_size,device),labels,types,t)
    if restored!=read_records(a.output/'dev_predictions.json'):raise ValueError('Cold reload differs from frozen dev predictions')
    test=make_rows(read_records(a.source/'CMeIE-V2_test.jsonl'),labels)
    pred=decode(test,score_edges(model,tokenizer,test,a.max_length,a.batch_size,device),labels,types,t)
    dump_records(a.output/'CMeIE-V2_test.jsonl',pred,jsonl=True)
    write_json(a.output/'restore_verification.json',{'dev_predictions_identical':True,'dev_count':len(dev),
        'test_count':len(test),'test_prediction_sha256':sha256(a.output/'CMeIE-V2_test.jsonl'),
        'checkpoint_sha256':{f.name:sha256(f) for f in (a.output/'checkpoint').glob('*.safetensors')}})
    print({'completed':True,'dev_f1':best,'best_epoch':best_epoch,'seconds':time.time()-started},flush=True)

if __name__=='__main__':main()
