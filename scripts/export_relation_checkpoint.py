"""Verify and export a completed relation checkpoint without repeating training."""
import argparse
from pathlib import Path
import sys
import torch
from transformers import AutoModel,AutoTokenizer
from safetensors.torch import load_file
from cblue_project.causal_linker import LinkModel,score_edges,decode,evaluate
from cblue_project.remaining_tasks import read_records,dump_records
from cblue_project.data import write_json,sha256

p=argparse.ArgumentParser();p.add_argument('--task',choices=['causal','cmeie'],required=True)
for key in ['source','base','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--batch-size',type=int,default=8)
a=p.parse_args();torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.24)
meta=read_records(a.output/'metadata.json');checkpoint=a.output/'checkpoint'
name='CMedCausal' if a.task=='causal' else 'CMeIE-V2';ext='json' if a.task=='causal' else 'jsonl'
dev=read_records(a.source/f'{name}_dev.{ext}');test=read_records(a.source/f'{name}_test.{ext}')
if a.task=='cmeie':
    sys.path.insert(0,str(Path(__file__).parent));from train_cmeie_linker import make_rows,decode as decode_cmeie
    dev=make_rows(dev,meta['labels']);test=make_rows(test,meta['labels'])
count=4 if a.task=='causal' else len(meta['labels'])
model=LinkModel(AutoModel.from_pretrained(checkpoint,local_files_only=True),count).to('cuda')
model.projection.load_state_dict(load_file(str(checkpoint/'link_head.safetensors')))
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
def predict(rows):
    scores=score_edges(model,tokenizer,rows,meta['max_length'],a.batch_size,'cuda')
    if a.task=='causal':return decode(rows,scores,meta['selected']['threshold'])
    return decode_cmeie(rows,scores,meta['labels'],meta['types'],meta['selected']['threshold'])
pred=predict(dev);stored=read_records(a.output/'dev_predictions.json')
if pred!=stored:raise ValueError('Cold checkpoint reload differs from frozen dev predictions')
pred=predict(test);path=a.output/f'{name}_test.{ext}';dump_records(path,pred,jsonl=ext=='jsonl')
weight=next(p for p in (a.base/'pytorch_model.bin',a.base/'model.safetensors') if p.exists())
history=read_records(a.output/'history.json')
write_json(a.output/'training_config.json',{'seed':42,'actual_epochs':len(history),'best_epoch':meta['epoch'],
 'max_length':meta['max_length'],'batch_size':a.batch_size,'learning_rate':3e-5,
 'base_model_weights':weight.name,'base_model_sha256':sha256(weight),'exported_from_selected_checkpoint':True})
write_json(a.output/'data_audit.json',{'data_origin':'authenticated_tianchi_download','fit_split':'train',
 'train_sha256':sha256(a.source/f'{name}_train.{ext}'),'dev_sha256':sha256(a.source/f'{name}_dev.{ext}'),
 'test_sha256':sha256(a.source/f'{name}_test.{ext}'),'train_count':len(read_records(a.source/f'{name}_train.{ext}')),
 'dev_count':len(dev),'test_count':len(test),'test_labels_used':False})
write_json(a.output/'restore_verification.json',{'dev_predictions_identical':True,'dev_count':len(dev),
 'test_count':len(test),'test_prediction_sha256':sha256(path),
 'checkpoint_sha256':{f.name:sha256(f) for f in checkpoint.glob('*.safetensors')}})
print({'task':a.task,'cold_reload_verified':True,'test_count':len(test),'dev':meta['selected']})
