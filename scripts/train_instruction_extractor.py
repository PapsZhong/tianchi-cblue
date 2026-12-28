"""Train a pinned instruction model with LoRA; export only dev-selected improvements."""
import argparse,copy,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,get_linear_schedule_with_warmup
from peft import LoraConfig,TaskType,get_peft_model,PeftModel
from cblue_project.data import sha256,write_json
from cblue_project.instruction_extraction import (SYSTEM,TASK_NAMES,prompt,target,decode_all,evaluate,
    load_baselines,primary,acceptable,read_records)


def inputs(tokenizer,task,row):
    return tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt(task,row)}],
                                        tokenize=True,add_generation_prompt=True)


def collate(rows,pad,device):
    width=max(len(x[0]) for x in rows)
    ids=torch.full((len(rows),width),pad,dtype=torch.long)
    attention=torch.zeros((len(rows),width),dtype=torch.long)
    labels=torch.full((len(rows),width),-100,dtype=torch.long)
    for i,(x,y) in enumerate(rows):
        ids[i,:len(x)]=torch.tensor(x);attention[i,:len(x)]=1;labels[i,:len(y)]=torch.tensor(y)
    return {'input_ids':ids.to(device),'attention_mask':attention.to(device),'labels':labels.to(device)}


def merged_inference_copy(model):
    """Merge a separate copy so BF16 rounding never changes the training base."""
    return copy.deepcopy(model).merge_and_unload(safe_merge=True)


@torch.inference_mode()
def generate(model,tokenizer,task,rows,batch_size,max_new,merge_for_eval=False):
    inference = merged_inference_copy(model) if merge_for_eval else model
    result = _generate(inference,tokenizer,task,rows,batch_size,max_new)
    if merge_for_eval:
        del inference
        torch.cuda.empty_cache()
    return result


def _generate(model,tokenizer,task,rows,batch_size,max_new):
    model.eval();results=[];tokenizer.padding_side='left'
    for start in range(0,len(rows),batch_size):
        batch=rows[start:start+batch_size]
        features=[{'input_ids':inputs(tokenizer,task,row)} for row in batch]
        tensors=tokenizer.pad(features,return_tensors='pt');tensors={k:v.to('cuda') for k,v in tensors.items()}
        output=model.generate(**tensors,max_new_tokens=max_new,do_sample=False,num_beams=1,
            use_cache=True,pad_token_id=tokenizer.pad_token_id,logits_to_keep=1)
        width=tensors['input_ids'].shape[1]
        results.extend(tokenizer.batch_decode(output[:,width:],skip_special_tokens=True))
        if (start//batch_size)%10==0:print(json.dumps({'inference_task':task,'completed':min(start+batch_size,len(rows)),'total':len(rows)}),flush=True)
    return results


def load_model(base):
    return AutoModelForCausalLM.from_pretrained(base,local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',low_cpu_mem_usage=True).to('cuda')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=TASK_NAMES,required=True)
    for key in ['project','base','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--epochs',type=int,required=True);p.add_argument('--eval-every',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--accumulation',type=int,default=8)
    p.add_argument('--eval-batch-size',type=int,default=8);p.add_argument('--max-length',type=int,default=2048)
    p.add_argument('--max-new-tokens',type=int,default=1536);p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--memory-fraction',type=float,default=.60)
    p.add_argument('--merge-for-eval',action='store_true',help='Evaluate a merged copy; keep the training base unchanged')
    p.add_argument('--defer-export',action='store_true',help='Finish training and dev selection; export predictions separately')
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'checkpoint').exists():raise ValueError('Use a new output directory')
    if not torch.cuda.is_available():raise ValueError('Instruction fine-tuning requires an available CUDA GPU')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    task=a.task;data=a.project/'data/alltasks_20261030';name=TASK_NAMES[task];source=data/'raw'/name
    train=read_records(source/(name+'_train.json'));dev=read_records(source/(name+'_dev.json'))
    test=read_records(source/(name+'_test.json'));dev_old,test_old=load_baselines(a.project,task)
    baseline=evaluate(task,dev_old,dev,data);write_json(out/'baseline_metrics.json',baseline)
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    encoded=[];lengths=[];dropped=[]
    for i,row in enumerate(train):
        prefix=inputs(tok,task,row);suffix=tok.encode(target(task,row),add_special_tokens=False)+[tok.eos_token_id]
        full=prefix+suffix;lengths.append(len(full))
        if len(full)>a.max_length:dropped.append(i);continue
        encoded.append((full,[-100]*len(prefix)+suffix))
    if len(dropped)>.05*len(train):raise ValueError('Too many long training rows; increase --max-length before training')
    write_json(out/'data_audit.json',{'data_origin':'locked_official_tianchi_archives','fit_split':'train','selection_split':'dev',
        'test_labels_used':False,'train_count':len(train),'train_rows_used':len(encoded),'dev_count':len(dev),'test_count':len(test),
        'train_sha256':sha256(source/(name+'_train.json')),'dev_sha256':sha256(source/(name+'_dev.json')),
        'test_sha256':sha256(source/(name+'_test.json')),'long_rows_excluded':dropped,'max_training_tokens':max(lengths),
        'baseline_job_id':50338,'baseline_submission_sha256':sha256(a.project/'submissions/cblue3_boost_v6_20261116.zip')})
    model=load_model(a.base)
    config=LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],bias='none')
    model=get_peft_model(model,config);model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad);total=sum(p.numel() for p in model.parameters())
    group_size=a.batch_size*a.accumulation;steps=a.epochs*math.ceil(len(encoded)/group_size)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.learning_rate,weight_decay=.01)
    scheduler=get_linear_schedule_with_warmup(optim,max(1,int(.05*steps)),steps)
    started=time.time();history=[];best=-float('inf');best_epoch=0
    print(json.dumps({'task':task,'train_examples':len(encoded),'dropped':len(dropped),'trainable_parameters':trainable,
                      'total_parameters':total,'baseline':baseline}),flush=True)
    for epoch in range(1,a.epochs+1):
        model.train();order=np.random.permutation(len(encoded));losses=[]
        for step,start in enumerate(range(0,len(order),group_size),1):
            group=order[start:start+group_size];n_batches=math.ceil(len(group)/a.batch_size)
            optim.zero_grad(set_to_none=True)
            for i in range(0,len(group),a.batch_size):
                batch=collate([encoded[int(j)] for j in group[i:i+a.batch_size]],tok.pad_token_id,'cuda')
                loss=model(**batch,use_cache=False).loss
                (loss/n_batches).backward();losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            optim.step();scheduler.step()
            if step%20==0:print(json.dumps({'task':task,'epoch':epoch,'optimizer_step':step,'loss':float(np.mean(losses[-a.accumulation*20:])),
                                          'seconds':time.time()-started}),flush=True)
        row={'epoch':epoch,'loss':float(np.mean(losses)),'seconds':time.time()-started}
        if epoch%a.eval_every==0 or epoch==a.epochs:
            raw=generate(model,tok,task,dev,a.eval_batch_size,a.max_new_tokens,a.merge_for_eval)
            pred,diag=decode_all(task,dev,raw,dev_old);metric=evaluate(task,pred,dev,data)
            score=primary(task,metric);row.update(metric=metric,diagnostics=diag,selection_score=score)
            if score>best:
                best=score;best_epoch=epoch;model.save_pretrained(out/'checkpoint',safe_serialization=True);tok.save_pretrained(out/'checkpoint')
                write_json(out/'dev_raw_predictions.json',raw);write_json(out/'dev_predictions.json',pred)
                write_json(out/'metrics.json',{'evaluation_split':'dev','selected':metric,'diagnostics':diag,'baseline':baseline,'epoch':epoch})
        history.append(row);write_json(out/'history.json',history);print(json.dumps({'task':task,**row},ensure_ascii=False),flush=True)
    config_record={**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'model_type':'qwen3_lora_structured_extraction',
        'base_model_id':'Qwen/Qwen3-4B-Instruct-2507','base_revision':read_records(a.base/'source_model.json')['revision'],
        'trainable_parameters':trainable,'total_parameters':total,'lora_rank':16,'lora_alpha':32,'prompt_tokens_supervised':False,
        'loss':'assistant output tokens only; padding labels=-100','selection_metric':{'text2dt':'official_tree_level_score','cdee':'strict_complete_event_micro_f1','causal':'local_relation_macro_f1_with_micro_guard'}[task]}
    write_json(out/'training_config.json',config_record)
    selected=read_records(out/'metrics.json');accepted=acceptable(task,selected['selected'],baseline,selected['diagnostics'])
    write_json(out/'metadata.json',{'model_type':config_record['model_type'],'task':task,'selected_epoch':best_epoch,
        'selected':selected['selected'],'baseline':baseline,'selection_split':'dev','accepted_on_dev':accepted,
        'base_model_id':config_record['base_model_id'],'base_revision':config_record['base_revision']})
    if a.defer_export:
        print(json.dumps({'task':task,'training_completed':True,'export_deferred':True,
                          'accepted':accepted,'best_epoch':best_epoch}),flush=True)
        return
    del model,optim;torch.cuda.empty_cache()
    if not accepted:
        print(json.dumps({'task':task,'completed':True,'accepted':False,'best_epoch':best_epoch,'seconds':time.time()-started}),flush=True);return
    # Fresh base+adapter load must reproduce full selected dev output before exporting test.
    restored=PeftModel.from_pretrained(load_model(a.base),out/'checkpoint',is_trainable=False)
    raw=generate(restored,tok,task,dev,a.eval_batch_size,a.max_new_tokens,a.merge_for_eval)
    if raw!=read_records(out/'dev_raw_predictions.json'):raise ValueError('Cold adapter reload changed dev generation')
    raw_test=generate(restored,tok,task,test,a.eval_batch_size,a.max_new_tokens,a.merge_for_eval)
    prediction,diag=decode_all(task,test,raw_test,test_old)
    path=out/(name+'_test.json');write_json(path,prediction);write_json(out/'test_raw_predictions.json',raw_test)
    write_json(out/'restore_verification.json',{'dev_generation_identical':True,'dev_count':len(dev),'test_count':len(test),
        'checkpoint_sha256':{p.name:sha256(p) for p in (out/'checkpoint').glob('*.safetensors')},
        'test_prediction_sha256':sha256(path),'test_diagnostics':diag})
    print(json.dumps({'task':task,'completed':True,'accepted':True,'best_epoch':best_epoch,'seconds':time.time()-started}),flush=True)

if __name__=='__main__':main()
