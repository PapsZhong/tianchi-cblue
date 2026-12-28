"""MacBERT GPLinker with explicit conditional-relation reconstruction.

Four internal edge types: causal, hypernym, condition->cause, condition->effect.
All spans use the official left-closed, right-open character offsets.
"""
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup
from safetensors.torch import save_file,load_file

from .data import sha256,write_json
from .remaining_tasks import read_records,canonical,set_f1,dump_records
from .span_model import SpanModel,multilabel_loss,make_windows,encode_windows,collate


def span(mention):
    return mention['start_idx'],mention['end_idx']


def edges(row):
    result=set()
    for r in row.get('relation_of_mention',[]):
        head=span(r['head'])
        if r['relation']==2:
            inner=r['tail'];cause,effect=span(inner['head']),span(inner['tail'])
            result.update(((cause,effect,0),(head,cause,2),(head,effect,3)))
        else:result.add((head,span(r['tail']),0 if r['relation']==1 else 1))
    return sorted(result)


def relation_key(r):
    head=(r['head']['mention'],*span(r['head']))
    tail=relation_key(r['tail']) if r['relation']==2 else (r['tail']['mention'],*span(r['tail']))
    return head,r['relation'],tail


class LinkModel(SpanModel):
    def __init__(self,encoder,relation_count=4):
        super().__init__(encoder,2+2*relation_count,64)

    def forward(self,inputs,valid):
        h=self.encoder(**inputs).last_hidden_state
        b,length,_=h.shape
        q,k=self.projection(h).reshape(b,length,self.heads,2,self.head_size).unbind(3)
        angles=(torch.arange(length,device=h.device).float()[:,None]*
                (10000**(-torch.arange(0,self.head_size,2,device=h.device).float()/self.head_size)))
        cos,sin=angles.cos()[None,:,None,:],angles.sin()[None,:,None,:]
        def rotate(x):
            even,odd=x[...,::2],x[...,1::2]
            return torch.stack((even*cos-odd*sin,even*sin+odd*cos),dim=-1).flatten(-2)
        # Position-sensitive entity and link heads retain relation direction.
        q,k=rotate(q),rotate(k)
        logits=torch.einsum('bihd,bjhd->bhij',q,k)/math.sqrt(self.head_size)
        mask=(valid[:,None,:,None]&valid[:,None,None,:]).expand(-1,self.heads,-1,-1).clone()
        mask[:,:2]&=torch.ones((length,length),dtype=torch.bool,device=h.device).triu()
        return logits.float().masked_fill(~mask,-1e12)


def prepare(rows,max_length):
    raw=[{'text':r['text'],'entities':[]} for r in rows]
    windows=make_windows(raw,max_length,overlap=96)
    for w in windows:
        shift=w['offset'];end=shift+len(w['text'])
        w['edges']=[((a-shift,b-shift),(c-shift,d-shift),k)
                    for (a,b),(c,d),k in rows[w['row']].get('_edges',edges(rows[w['row']]))
                    if shift<=a<b<=end and shift<=c<d<=end]
    return windows


def batch(tokenizer,encoded,windows,ids,device,training=False,relation_count=4):
    inputs,valid,_=collate(tokenizer,encoded,windows,ids,[],device,False)
    if not training:return inputs,valid,None
    length=inputs['input_ids'].shape[1]
    target=torch.zeros((len(ids),2+2*relation_count,length,length))
    for bi,wi in enumerate(ids):
        offsets=encoded['offset_mapping'][wi]
        starts={a:i for i,(a,b) in enumerate(offsets) if b>a}
        ends={b:i for i,(a,b) in enumerate(offsets) if b>a}
        for (a,b),(c,d),kind in windows[wi]['edges']:
            if a in starts and b in ends and c in starts and d in ends:
                sa,eb,sc,ed=starts[a],ends[b],starts[c],ends[d]
                target[bi,0,sa,eb]=1;target[bi,1,sc,ed]=1
                target[bi,2+kind,sa,sc]=1;target[bi,2+relation_count+kind,eb,ed]=1
    return inputs,valid,target.to(device)


@torch.inference_mode()
def score_edges(model,tokenizer,rows,max_length=384,batch_size=8,device='cuda',floor=-1.):
    windows=prepare(rows,max_length);encoded=encode_windows(tokenizer,windows,max_length)
    predictions=[{} for _ in rows];model.eval()
    for start in range(0,len(windows),batch_size):
        ids=list(range(start,min(start+batch_size,len(windows))))
        inputs,valid,_=batch(tokenizer,encoded,windows,ids,device)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
            values=model(inputs,valid)
        values=values.cpu().numpy()
        for bi,wi in enumerate(ids):
            scores=values[bi];offsets=encoded['offset_mapping'][wi];shift=windows[wi]['offset']
            subjects=np.argwhere(scores[0]>floor);objects=np.argwhere(scores[1]>floor)
            for a,b in subjects:
                for c,d in objects:
                    relations=(model.heads-2)//2
                    strengths=np.minimum(np.minimum(scores[0,a,b],scores[1,c,d]),
                                         np.minimum(scores[2:2+relations,a,c],scores[2+relations:,b,d]))
                    for kind in np.flatnonzero(strengths>floor):
                        key=((offsets[a][0]+shift,offsets[b][1]+shift),
                             (offsets[c][0]+shift,offsets[d][1]+shift),int(kind))
                        target=predictions[windows[wi]['row']]
                        target[key]=max(target.get(key,-math.inf),float(strengths[kind]))
    return predictions


def decode(rows,scored,threshold=0.):
    predictions=[]
    for row,scores in zip(rows,scored):
        text=row['text'];hits={edge for edge,value in scores.items() if value>threshold}
        def mention(s,tail=False):
            a,b=s;out={'mention':text[a:b],'start_idx':a,'end_idx':b}
            if tail:out['type']='mention'
            return out
        results={};conditional_pairs=set()
        causes=[(c,a) for c,a,k in hits if k==2]
        for condition,cause in causes:
            for a,effect,k in hits:
                if k!=0 or a!=cause or (condition,effect,3) not in hits:continue
                inner={'type':'relation','head':mention(cause),'relation':1,'tail':mention(effect)}
                out={'head':mention(condition),'relation':2,'tail':inner}
                results[canonical(out)]=out;conditional_pairs.add((cause,effect))
        for head,tail,kind in sorted(hits):
            if kind not in (0,1) or (kind==0 and (head,tail) in conditional_pairs):continue
            out={'head':mention(head),'relation':1 if kind==0 else 3,'tail':mention(tail,True)}
            results[canonical(out)]=out
        predictions.append({'text':text,'relation_of_mention':list(results.values())})
    return predictions


def evaluate(pred,gold):
    return set_f1([[relation_key(r) for r in row['relation_of_mention']] for row in pred],
                  [[relation_key(r) for r in row['relation_of_mention']] for row in gold])


def fit(source,base,output,epochs=10,max_length=384,batch_size=8,seed=42):
    source,base,output=Path(source),Path(base),Path(output)
    if (output/'checkpoint').exists():raise ValueError('Use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.24)
    train=read_records(source/'CMedCausal_train.json');dev=read_records(source/'CMedCausal_dev.json')
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    model=LinkModel(AutoModel.from_pretrained(base,local_files_only=True)).to(device)
    windows=prepare(train,max_length);encoded=encode_windows(tokenizer,windows,max_length)
    optim=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    total=epochs*math.ceil(len(windows)/batch_size)
    schedule=get_linear_schedule_with_warmup(optim,max(1,int(total*.1)),total)
    best=-1.;history=[];best_epoch=0;started=time.time()
    print({'device':device,'train_windows':len(windows),'epochs':epochs},flush=True)
    for epoch in range(1,epochs+1):
        model.train();order=np.random.permutation(len(windows));losses=[]
        for i in range(0,len(order),batch_size):
            inputs,valid,gold=batch(tokenizer,encoded,windows,order[i:i+batch_size].tolist(),device,True)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                logits=model(inputs,valid);loss=multilabel_loss(logits,gold)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step();schedule.step();losses.append(float(loss.detach()))
        scored=score_edges(model,tokenizer,dev,max_length,batch_size,device)
        choices=[{'threshold':threshold,**evaluate(decode(dev,scored,threshold),dev)} for threshold in (-.5,0.,.5,1.)]
        choice=max(choices,key=lambda x:x['micro_f1'])
        record={'epoch':epoch,'loss':float(np.mean(losses)),'seconds':time.time()-started,**choice}
        history.append(record);write_json(output/'history.json',history);print(record,flush=True)
        if choice['micro_f1']>best:
            best=choice['micro_f1'];best_epoch=epoch
            checkpoint=output/'checkpoint';checkpoint.mkdir(exist_ok=True)
            model.encoder.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.projection.state_dict().items()},str(checkpoint/'link_head.safetensors'))
            write_json(output/'metadata.json',{'model_type':'macbert_gplinker_causal','epoch':epoch,
                'max_length':max_length,'selected':choice,'fit_split':'train','selection_split':'dev'})
            write_json(output/'metrics.json',{'evaluation_split':'dev','selected':choice,'epoch':epoch,'candidates':choices})
            dump_records(output/'dev_predictions.json',decode(dev,scored,choice['threshold']))
        if epoch-best_epoch>=3:break
    write_json(output/'training_config.json',{'seed':seed,'epochs':epochs,'actual_epochs':epoch,
        'max_length':max_length,'batch_size':batch_size,'learning_rate':3e-5,'base_model':str(base),
        'encoder_sha256':sha256(next(p for p in (base/'pytorch_model.bin',base/'model.safetensors') if p.exists())), 'head_types':['subject','object','causal_head','hypernym_head','condition_cause_head','condition_effect_head','causal_tail','hypernym_tail','condition_cause_tail','condition_effect_tail']})
    write_json(output/'data_audit.json',{'data_origin':'authenticated_tianchi_download','fit_split':'train',
        'train_sha256':sha256(source/'CMedCausal_train.json'),'dev_sha256':sha256(source/'CMedCausal_dev.json'),
        'test_sha256':sha256(source/'CMedCausal_test.json'),'train_count':len(train),'dev_count':len(dev),
        'train_windows':len(windows),'test_labels_used':False})
    # Cold load the selected checkpoint and reproduce dev output before exporting test.
    del model,optim
    if device=='cuda':torch.cuda.empty_cache()
    model=LinkModel(AutoModel.from_pretrained(output/'checkpoint',local_files_only=True)).to(device)
    model.projection.load_state_dict(load_file(str(output/'checkpoint/link_head.safetensors')))
    meta=__import__('json').loads((output/'metadata.json').read_text());threshold=meta['selected']['threshold']
    restored=decode(dev,score_edges(model,tokenizer,dev,max_length,batch_size,device),threshold)
    stored=read_records(output/'dev_predictions.json')
    if restored!=stored:raise ValueError('Cold checkpoint reload changed dev predictions')
    test=read_records(source/'CMedCausal_test.json')
    pred=decode(test,score_edges(model,tokenizer,test,max_length,batch_size,device),threshold)
    dump_records(output/'CMedCausal_test.json',pred)
    write_json(output/'restore_verification.json',{'dev_predictions_identical':True,'dev_count':len(dev),
        'test_count':len(test),'test_prediction_sha256':sha256(output/'CMedCausal_test.json'),
        'checkpoint_sha256':{f.name:sha256(f) for f in (output/'checkpoint').glob('*.safetensors')}})
    print({'completed':True,'best_epoch':best_epoch,'dev_f1':best,'seconds':time.time()-started},flush=True)
