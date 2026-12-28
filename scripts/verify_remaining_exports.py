"""Cold-load selected lexical models and regenerate the frozen test predictions."""
import argparse
import gc
from pathlib import Path
import joblib
from cblue_project.data import sha256,write_json
from cblue_project.remaining_tasks import read_records
from cblue_project.medical_retrieval import read_tsv
from cblue_project.full_submission import SPECS

p=argparse.ArgumentParser()
for key in ['data','models','reports']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();selection=read_records(a.reports/'model_selection.json');checks=[]
for choice in selection['tasks']:
    task=choice['task'];folder=a.models/choice['selected_model'];filename=choice['filename']
    source=a.data/'raw'/SPECS[task][3]
    if (folder/'checkpoint').exists():
        proof=read_records(folder/'restore_verification.json')
        if proof['dev_predictions_identical'] is not True or proof['test_prediction_sha256']!=sha256(folder/filename):raise ValueError('Invalid neural restore proof')
        if not proof.get('checkpoint_sha256'):raise ValueError('Missing checkpoint fingerprints')
        for name,digest in proof['checkpoint_sha256'].items():
            if sha256(folder/'checkpoint'/name)!=digest:raise ValueError('Checkpoint changed after reload verification')
        checks.append({'task':task,'neural_checkpoint_restore_verified':True,**proof})
        continue
    model=joblib.load(folder/'model.joblib');meta=read_records(folder/'metadata.json')
    if sha256(folder/'model.joblib')!=meta['model_sha256']:raise ValueError('Lexical model fingerprint changed')
    if task=='ir':
        rows=read_tsv(source/'KUAKE-IR_test.query.txt')
        pred=model.predict(rows) if choice['selected_model']=='ir_bm25' else model.predict(rows,meta['selected']['train_weight'])
        expected=[(q,ids.split(',')) for q,ids in read_tsv(folder/filename)]
    else:
        rows=read_records(source/filename)
        param={'cdee':'longest','text2dt':'k','meddg':'recent_weight','cmeie':'threshold','causal':'k'}[task]
        pred=model.predict(rows,**{param:meta['selected'][param]})
        expected=read_records(folder/filename)
    if pred!=expected:raise ValueError('Cold model reload changed test output: '+task)
    checks.append({'task':task,'model_sha256':sha256(folder/'model.joblib'),
                   'test_prediction_sha256':sha256(folder/filename),'cold_test_predictions_identical':True,
                   'test_count':len(rows)})
    print({'task':task,'cold_test_predictions_identical':True},flush=True)
    del model,rows,pred,expected;gc.collect()
write_json(a.reports/'model_restore_verification.json',{'all_selected_models_verified':True,'checks':checks})
