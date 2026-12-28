import copy
import importlib.util
import json
from pathlib import Path

import pytest

from cblue_project.instruction_extraction import (
    acceptable, blend_causal_relations, decode, decode_tree, grounded_relation, json_array, prompt,
)
from cblue_project.full_submission import validate_causal
from cblue_project.remaining_tasks import valid_tree


def test_json_output_rejects_prose_and_trailing_material():
    assert json_array('```json\n[]\n```') == []
    for text in ('答案：[]', '[] 解释', '{}', '[1] [2]'):
        with pytest.raises(ValueError):
            json_array(text)


def test_tree_repair_preserves_triples_and_adds_missing_branch():
    tree = decode_tree([['C', 'null', [['患者', '临床表现', '发热']]],
                        ['D', 'null', [['患者', '治疗药物', '退热药']]]])
    assert valid_tree(tree) and len(tree) == 3
    assert tree[1]['triples'][0][-1] == '退热药'
    assert tree[2] == {'role': 'D', 'triples': [], 'logical_rel': 'null'}
    with pytest.raises(ValueError):
        decode_tree([['D', 'null', [['患者', '未知关系', '发热']]]])


def test_nested_causal_relation_is_grounded_in_actual_source_offsets():
    text = '感染时，发热引起头痛。'
    relation = grounded_relation(text, ['感染', 2, ['发热', 1, '头痛']])
    validate_causal(text, relation)
    assert relation['tail']['head']['start_idx'] == 4
    assert grounded_relation(text, ['不存在的原因', 1, '头痛']) is None
    assert grounded_relation(text, ['感染', 2, ['发热', 2, '头痛']]) is None


def test_invalid_output_uses_independent_baseline_and_copies_it():
    row = {'text': '发热', 'relation_of_mention': ['HIDDEN_GOLD']}
    fallback = {'text': '发热', 'relation_of_mention': []}
    result, valid = decode('causal', row, '无法回答', fallback)
    assert not valid and result == fallback and result is not fallback
    result['relation_of_mention'].append('changed')
    assert fallback['relation_of_mention'] == []
    result, valid = decode('causal', row, '[]', fallback)
    assert valid and result['relation_of_mention'] == []


def test_prompt_ignores_labels_and_cdee_keeps_negation():
    row = {'id': 'x', 'text': '未见右肺结节', 'event': ['HIDDEN_GOLD']}
    without_labels = {k: v for k, v in row.items() if k != 'event'}
    assert prompt('cdee', row) == prompt('cdee', without_labels)
    value = [['结节', '否定', [], ['右肺', '右肺']]]
    pred, valid = decode('cdee', row, json.dumps(value, ensure_ascii=False), {})
    assert valid and pred['event'][0]['tendency'] == '否定'
    assert pred['event'][0]['anatomy_list'] == ['右肺']


def test_selection_requires_content_and_relation_micro_guard():
    assert not acceptable('text2dt', {'tree_level_score': .5, 'triplet_f1': .1},
                          {'tree_level_score': .16, 'triplet_f1': .22},
                          {'raw_parse_success_rate': 1.})
    assert not acceptable('causal', {'macro_f1': .5, 'micro_f1': .3},
                          {'macro_f1': .31, 'micro_f1': .44},
                          {'raw_parse_success_rate': 1.})


def test_relation_ensemble_preserves_baseline_type_and_rejects_misaligned_text():
    text = '感染引起发热伴头痛'
    old_cause = grounded_relation(text, ['感染', 1, '发热'])
    old_type3 = grounded_relation(text, ['感染', 3, '发热'])
    new_cause = grounded_relation(text, ['感染', 1, '头痛'])
    new_type3 = grounded_relation(text, ['发热', 3, '头痛'])
    condition = grounded_relation(text, ['感染', 2, ['发热', 1, '头痛']])
    baseline = [{'text': text, 'relation_of_mention': [old_cause, old_type3]}]
    lora = [{'text': text, 'relation_of_mention': [new_cause, condition, new_type3]}]
    original = copy.deepcopy((baseline, lora))
    policy = {'1': 'lora', '2': 'lora', '3': 'baseline'}
    selected = blend_causal_relations([{'text': text}], lora, baseline, policy)
    assert selected[0]['relation_of_mention'] == [new_cause, condition, old_type3]
    for relation in selected[0]['relation_of_mention']:
        validate_causal(text, relation)
    selected[0]['relation_of_mention'][0]['head']['mention'] = 'changed'
    assert (baseline, lora) == original
    with pytest.raises(ValueError, match='source text'):
        blend_causal_relations([{'text': 'different'}], lora, baseline, policy)


def test_training_masks_prompt_and_padding_but_supervises_real_eos():
    path = Path(__file__).resolve().parents[1] / 'scripts/train_instruction_extractor.py'
    spec = importlib.util.spec_from_file_location('instruction_trainer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    batch = module.collate([([10, 20, 2], [-100, 20, 2]), ([10, 2], [-100, 2])], 2, 'cpu')
    assert batch['labels'].tolist() == [[-100, 20, 2], [-100, 2, -100]]
    assert batch['attention_mask'].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_inference_merge_keeps_original_trainable_model_unchanged():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM
    path = Path(__file__).resolve().parents[1] / 'scripts/train_instruction_extractor.py'
    spec = importlib.util.spec_from_file_location('instruction_trainer_merge', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj'], task_type='CAUSAL_LM'))
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            parameter.data.fill_(.01)
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.eval()
    merged = module.merged_inference_copy(model).eval()
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())
    assert any('lora_' in name for name, _ in model.named_parameters())
    assert not any('lora_' in name for name, _ in merged.named_parameters())
    tokens = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        assert torch.allclose(model(tokens).logits, merged(tokens).logits, atol=1e-5, rtol=1e-4)
