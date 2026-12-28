"""Select only completed models using official dev, then freeze six test files."""
import argparse
from pathlib import Path
import shutil
from cblue_project.data import write_json,sha256
from cblue_project.remaining_tasks import read_records
from cblue_project.full_submission import SPECS

CANDIDATES={'cmeie':('cmeie_lexical','cmeie_macbert'),'causal':('causal_lexical','causal_macbert'),
 'cdee':('cdee_lexical',),'ir':('ir_tfidf','ir_bm25'),'meddg':('meddg_retrieval',),
 'text2dt':('text2dt_lexical','text2dt_generalized')}
METRICS={'cmeie':'micro_f1','causal':'micro_f1','cdee':'micro_f1','ir':'mrr_at_10',
 'meddg':'average','text2dt':'tree_level_score'}
p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True)
p.add_argument('--reports',type=Path,required=True);a=p.parse_args();rows=[]
predictions=a.models/'predictions';predictions.mkdir(exist_ok=True)
for task,names in CANDIDATES.items():
    candidates=[]
    for name in names:
        folder=a.models/name;meta=read_records(folder/'metadata.json');metric=METRICS[task]
        # A selected checkpoint that has not completed test export is not deliverable.
        prediction=folder/SPECS[task][0]
        if not prediction.exists():raise ValueError('Model export incomplete: '+name)
        candidates.append({'model':name,'score':meta['selected'][metric],
            'model_type':meta['model_type'],'metric':metric,'selected':meta['selected'],
            'metadata_sha256':sha256(folder/'metadata.json'),'test_prediction_sha256':sha256(prediction)})
    best=max(candidates,key=lambda x:x['score']);origin=a.models/best['model']/SPECS[task][0]
    target=predictions/SPECS[task][0];shutil.copy2(origin,target)
    rows.append({'task':task,'metric':METRICS[task],'evaluation_split':'dev','selected_model':best['model'],
                 'selected_score':best['score'],'filename':target.name,'prediction_sha256':sha256(target),
                 'candidates':candidates})
result={'selection_split':'dev','test_labels_used':False,'tasks':rows,
        'prior_13_metrics_source_job':50293,'new_task_count':6,'all_completed_candidate_count':sum(map(len,CANDIDATES.values()))}
write_json(a.reports/'model_selection.json',result)
for row in rows:print(row['task'],row['selected_model'],row['selected_score'])
