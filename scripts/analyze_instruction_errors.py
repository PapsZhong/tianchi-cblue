"""Supplement strict dev scores with attribute, tree-shape and grounding checks."""
import argparse
from pathlib import Path
import json

from cblue_project.data import write_json
from cblue_project.instruction_extraction import (TASK_NAMES, evaluate, grounded_relation,
                                                 json_array, load_baselines, read_records)
from cblue_project.remaining_tasks import set_f1


def compact_relation(relation):
    tail = compact_relation(relation['tail']) if relation['relation'] == 2 else relation['tail']['mention']
    return relation['head']['mention'], relation['relation'], tail


def details(task, predictions, gold, data):
    metric = evaluate(task, predictions, gold, data)
    if task == 'text2dt':
        shape = lambda row: [(node['role'], node['logical_rel']) for node in row['tree']]
        metric['tree_shape_and_logic_exact_accuracy'] = sum(shape(a) == shape(b) for a, b in zip(predictions, gold)) / len(gold)
        metric['mean_predicted_nodes'] = sum(len(r['tree']) for r in predictions) / len(gold)
        metric['mean_gold_nodes'] = sum(len(r['tree']) for r in gold) / len(gold)
    elif task == 'cdee':
        metric['core_only'] = set_f1([[e['core_name'] for e in r['event']] for r in predictions],
                                    [[e['core_name'] for e in r['event']] for r in gold])
        metric['core_and_tendency'] = set_f1([[(e['core_name'], e['tendency']) for e in r['event']] for r in predictions],
                                            [[(e['core_name'], e['tendency']) for e in r['event']] for r in gold])
    else:
        metric['mention_text_only_without_offsets'] = set_f1([[compact_relation(e) for e in r['relation_of_mention']] for r in predictions],
                                                           [[compact_relation(e) for e in r['relation_of_mention']] for r in gold])
    return metric


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.project / 'data/alltasks_20261030'
    results = {'evaluation_split': 'dev', 'supplementary_metrics_are_not_official_online_scores': True, 'tasks': {}}
    for task, name in TASK_NAMES.items():
        gold = read_records(data / 'raw' / name / (name + '_dev.json'))
        old, _ = load_baselines(args.project, task)
        selected = read_records(args.artifacts / (task + '_qwen') / 'dev_predictions.json')
        raw = read_records(args.artifacts / (task + '_qwen') / 'dev_raw_predictions.json')
        raw_diagnostics = {'json_syntax_failures': 0, 'count': len(raw)}
        if task == 'causal':
            raw_diagnostics.update(raw_relations_in_valid_json=0, relations_rejected_by_shape_or_source_grounding=0)
        for row, text in zip(gold, raw):
            try:
                values = json_array(text)
            except (ValueError, TypeError):
                raw_diagnostics['json_syntax_failures'] += 1
                continue
            if task == 'causal':
                raw_diagnostics['raw_relations_in_valid_json'] += len(values)
                raw_diagnostics['relations_rejected_by_shape_or_source_grounding'] += sum(grounded_relation(row['text'], item) is None for item in values)
        results['tasks'][task] = {'previous': details(task, old, gold, data),
                                 'instruction_lora': details(task, selected, gold, data),
                                 'selected_raw_output_diagnostics': raw_diagnostics}
    hybrid = args.artifacts / 'causal_hybrid'
    if (hybrid / 'metadata.json').exists():
        gold = read_records(data / 'raw/CMedCausal/CMedCausal_dev.json')
        results['causal_relation_ensemble'] = {
            'metrics': details('causal', read_records(hybrid / 'dev_predictions.json'), gold, data),
            'policy_selection': read_records(hybrid / 'relation_policy.json'),
            'additional_training_performed': False}
    write_json(args.output, results)
    print(json.dumps({'error_analysis_saved': str(args.output), 'evaluation_split': 'dev'}))
