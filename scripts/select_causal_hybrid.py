"""Select one global prediction source per causal relation using dev only."""
import argparse
import json
from pathlib import Path
from shutil import copy2, copytree

from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import (acceptable, blend_causal_relations, evaluate,
                                                 load_baselines, read_records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('project', 'lora', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new ensemble output directory')
    metadata = read_records(args.lora / 'metadata.json')
    original = read_records(args.lora / 'metrics.json')
    data = args.project / 'data/alltasks_20261030'
    gold = read_records(data / 'raw/CMedCausal/CMedCausal_dev.json')
    baseline, _ = load_baselines(args.project, 'causal')
    lora = read_records(args.lora / 'dev_predictions.json')
    old_score = evaluate('causal', baseline, gold, data)
    new_score = evaluate('causal', lora, gold, data)
    policy = {str(kind): ('lora' if new_score['per_relation'][str(kind)]['micro_f1'] >
                         old_score['per_relation'][str(kind)]['micro_f1'] else 'baseline') for kind in (1, 2, 3)}
    prediction = blend_causal_relations(gold, lora, baseline, policy)
    metric = evaluate('causal', prediction, gold, data)
    if not acceptable('causal', metric, old_score, original['diagnostics']):
        raise ValueError('Relation ensemble did not pass the unchanged dev acceptance gate')
    args.output.mkdir(parents=True)
    copytree(args.lora / 'checkpoint', args.output / 'checkpoint')
    for name in ('data_audit.json', 'dev_raw_predictions.json', 'baseline_metrics.json'):
        copy2(args.lora / name, args.output / name)
    copy2(args.lora / 'history.json', args.output / 'upstream_history.json')
    config = read_records(args.lora / 'training_config.json')
    config.update(model_type='qwen3_lora_gplinker_relation_hybrid', upstream_lora=str(args.lora),
                  relation_policy_selection='one global source per relation; higher dev F1; ties prefer baseline')
    write_json(args.output / 'training_config.json', config)
    policy_record = {'policy': policy, 'selection_split': 'dev', 'additional_training_performed': False,
                     'test_labels_used': False, 'policy_fixed_for_all_test_rows': True,
                     'baseline_per_relation': old_score['per_relation'], 'lora_per_relation': new_score['per_relation'],
                     'upstream_adapter_sha256': {p.name: sha256(p) for p in (args.output / 'checkpoint').glob('*.safetensors')},
                     'baseline_job_id': 50338, 'baseline_submission_sha256': read_records(args.lora / 'data_audit.json')['baseline_submission_sha256']}
    write_json(args.output / 'relation_policy.json', policy_record)
    write_json(args.output / 'dev_predictions.json', prediction)
    write_json(args.output / 'metrics.json', {'evaluation_split': 'dev', 'selected': metric, 'baseline': old_score,
               'diagnostics': original['diagnostics'], 'epoch': metadata['selected_epoch'], 'upstream_pure_lora': new_score})
    write_json(args.output / 'history.json', [{'stage': 'relation_policy_selection_no_additional_training',
               'epoch': metadata['selected_epoch'], 'metric': metric}])
    write_json(args.output / 'metadata.json', {**metadata, 'model_type': config['model_type'], 'selected': metric,
               'accepted_on_dev': True, 'upstream_pure_lora_accepted_on_dev': metadata['accepted_on_dev'], 'relation_policy': policy})
    print(json.dumps({'policy': policy, 'macro_f1': metric['macro_f1'], 'micro_f1': metric['micro_f1'], 'accepted': True}), flush=True)
