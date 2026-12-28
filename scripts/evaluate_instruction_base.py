"""Development-only control: the same Qwen prompts without a trained adapter."""
import argparse
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer

from train_instruction_extractor import generate, load_model
from cblue_project.data import write_json
from cblue_project.instruction_extraction import TASK_NAMES, decode_all, evaluate, load_baselines, read_records


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'base', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if (args.output / 'metrics.json').exists():
        raise ValueError('Control already completed; use a new directory')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.60)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = load_model(args.base)
    results = {}
    for task, name in TASK_NAMES.items():
        rows = read_records(args.project / 'data/alltasks_20261030/raw' / name / (name + '_dev.json'))
        fallback, _ = load_baselines(args.project, task)
        raw = generate(model, tokenizer, task, rows, 8, 1536 if task == 'causal' else 1024)
        predictions, diagnostics = decode_all(task, rows, raw, fallback)
        metric = evaluate(task, predictions, rows, args.project / 'data/alltasks_20261030')
        results[task] = {'metrics': metric, 'diagnostics': diagnostics}
        write_json(args.output / (task + '_dev_raw_predictions.json'), raw)
        write_json(args.output / (task + '_dev_predictions.json'), predictions)
        print(json.dumps({'task': task, **results[task]}, ensure_ascii=False), flush=True)
        write_json(args.output / 'progress.json', results)
    write_json(args.output / 'metrics.json', {'evaluation_split': 'dev', 'model_type': 'qwen3_zero_shot_same_prompt',
        'base_revision': read_records(args.base / 'source_model.json')['revision'], 'trained_adapter_used': False,
        'test_generation_performed': False, 'results': results})


if __name__ == '__main__':
    main()
