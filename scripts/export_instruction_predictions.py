"""Cold-verify a selected adapter and export test with a separate batch size."""
import argparse
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer

from train_instruction_extractor import generate, load_model
from cblue_project.data import sha256, write_json
from cblue_project.instruction_extraction import (TASK_NAMES, blend_causal_relations, decode_all,
                                                 load_baselines, read_records)


def main():
    parser = argparse.ArgumentParser()
    for name in ('project', 'base', 'model-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--test-batch-size', type=int, default=32)
    args = parser.parse_args()
    out = args.model_dir
    selected = read_records(out / 'metadata.json')
    config = read_records(out / 'training_config.json')
    if not selected['accepted_on_dev']:
        raise ValueError('Selected adapter failed the development-set acceptance gate')
    if (out / 'restore_verification.json').exists():
        raise ValueError('Export already verified; use the existing immutable predictions')
    task = selected['task']
    name = TASK_NAMES[task]
    destination = out / (name + '_test.json')
    if destination.exists():
        raise ValueError('Unverified prediction already exists; inspect before exporting')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.60)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = PeftModel.from_pretrained(load_model(args.base), out / 'checkpoint', is_trainable=False)
    merged = config.get('merge_for_eval', False)
    if merged:
        model = model.merge_and_unload(safe_merge=True)
    source = args.project / 'data/alltasks_20261030/raw' / name
    dev = read_records(source / (name + '_dev.json'))
    test = read_records(source / (name + '_test.json'))
    _, baseline = load_baselines(args.project, task)
    before = {path.name: sha256(path) for path in (out / 'checkpoint').glob('*.safetensors')}
    raw = generate(model, tokenizer, task, dev, config['eval_batch_size'], config['max_new_tokens'])
    if raw != read_records(out / 'dev_raw_predictions.json'):
        raise ValueError('Cold adapter reload changed selected dev generation')
    print(json.dumps({'task': task, 'cold_dev_generation_identical': True, 'dev_count': len(dev)}), flush=True)
    raw_test = generate(model, tokenizer, task, test, args.test_batch_size, config['max_new_tokens'])
    prediction, diagnostics = decode_all(task, test, raw_test, baseline)
    policy_path = out / 'relation_policy.json'
    if policy_path.exists():
        if task != 'causal':
            raise ValueError('Relation policy is only defined for CMedCausal')
        prediction = blend_causal_relations(test, prediction, baseline, read_records(policy_path)['policy'])
    after = {path.name: sha256(path) for path in (out / 'checkpoint').glob('*.safetensors')}
    if not before or before != after:
        raise ValueError('Selected adapter changed during export')
    write_json(destination, prediction)
    write_json(out / 'test_raw_predictions.json', raw_test)
    export_config = {'exporter': 'scripts/export_instruction_predictions.py',
                     'exporter_sha256': sha256(Path(__file__)), 'base_revision': selected['base_revision'],
                     'merge_for_eval': merged, 'dev_batch_size': config['eval_batch_size'],
                     'test_batch_size': args.test_batch_size, 'max_new_tokens': config['max_new_tokens']}
    if policy_path.exists():
        export_config['relation_policy_sha256'] = sha256(policy_path)
    write_json(out / 'export_config.json', export_config)
    write_json(out / 'restore_verification.json', {'dev_generation_identical': True, 'dev_count': len(dev),
               'test_count': len(test), 'checkpoint_sha256': after, 'test_prediction_sha256': sha256(destination),
               'test_diagnostics': diagnostics, 'export_config': export_config})
    print(json.dumps({'task': task, 'export_complete': True, 'test_count': len(test)}), flush=True)


if __name__ == '__main__':
    main()
