"""Replace only dev-approved, cold-reloaded extraction models in evaluated v11."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from cblue_project.data import sha256, write_json
from cblue_project.full_submission import SPECS, validate_remaining
from cblue_project.instruction_extraction import (
    TASK_NAMES, acceptable, blend_causal_relations, decode_all, evaluate, load_baselines, read_records,
)

BASE_SHA = 'de475e378ffe0af34fc333838aca375ab596a2abcfbf288517d2e675a8e0de16'
MODEL = 'MacBERT-Qwen3-v12-20261118'


def prepare(project, artifacts, output, reports):
    project, artifacts, output, reports = map(Path, (project, artifacts, output, reports))
    base = project / 'submissions/cblue3_boost_v6_20261116.zip'
    if sha256(base) != BASE_SHA:
        raise ValueError('Expected immutable evaluated v11 (job 50338)')
    data = project / 'data/alltasks_20261030'
    manifest = read_records(data / 'source_manifest.json')
    checker_archive = project / 'data/top10_20261029/tianchi_official_archives/format_checker_20230510.zip'
    with zipfile.ZipFile(base) as archive:
        if len(archive.namelist()) != 18 or archive.testzip() is not None:
            raise ValueError('Invalid evaluated baseline ZIP')
        old = {name: archive.read(name) for name in archive.namelist()}
    payload = dict(old)
    checks = []
    for task, name in TASK_NAMES.items():
        folder = artifacts / (task + '_qwen')
        if task == 'causal' and (artifacts / 'causal_hybrid/metadata.json').exists():
            folder = artifacts / 'causal_hybrid'
        metadata_path = folder / 'metadata.json'
        if not metadata_path.exists():
            raise ValueError('Trial incomplete: ' + task)
        metadata = read_records(metadata_path)
        if not metadata['accepted_on_dev']:
            continue
        audit = read_records(folder / 'data_audit.json')
        config = read_records(folder / 'training_config.json')
        proof = read_records(folder / 'restore_verification.json')
        if audit['test_labels_used'] or audit['fit_split'] != 'train' or config['prompt_tokens_supervised']:
            raise ValueError('Training split/masking audit failed')
        for split in ('train', 'dev', 'test'):
            raw = data / 'raw' / name / (name + '_' + split + '.json')
            if sha256(raw) != audit[split + '_sha256'] or sha256(raw) != manifest['files'][str(raw.relative_to(data))]['sha256']:
                raise ValueError('Official split changed: ' + str(raw))
        gold = read_records(data / 'raw' / name / (name + '_dev.json'))
        baseline, test_old = load_baselines(project, task)
        pred, diagnostics = decode_all(task, gold, read_records(folder / 'dev_raw_predictions.json'), baseline)
        policy_path = folder / 'relation_policy.json'
        if policy_path.exists():
            pred = blend_causal_relations(gold, pred, baseline, read_records(policy_path)['policy'])
        metric = evaluate(task, pred, gold, data)
        if pred != read_records(folder / 'dev_predictions.json') or not acceptable(task, metric, evaluate(task, baseline, gold, data), diagnostics):
            raise ValueError('Saved dev evidence failed re-evaluation: ' + task)
        if not proof['dev_generation_identical'] or proof['dev_count'] != len(gold) or not proof['checkpoint_sha256']:
            raise ValueError('Cold model reload not verified')
        for filename, digest in proof['checkpoint_sha256'].items():
            if sha256(folder / 'checkpoint' / filename) != digest:
                raise ValueError('Selected adapter changed')
        filename, _, checker, _ = SPECS[task]
        prediction = folder / filename
        if sha256(prediction) != proof['test_prediction_sha256']:
            raise ValueError('Selected test output changed')
        source = data / 'raw' / name / filename
        decoded, test_diagnostics = decode_all(task, read_records(source), read_records(folder / 'test_raw_predictions.json'), test_old)
        if policy_path.exists():
            if proof['export_config']['relation_policy_sha256'] != sha256(policy_path):
                raise ValueError('Causal ensemble policy changed after cold export')
            decoded = blend_causal_relations(read_records(source), decoded, test_old, read_records(policy_path)['policy'])
        if decoded != read_records(prediction) or test_diagnostics != proof['test_diagnostics']:
            raise ValueError('Test output does not match saved raw generation')
        check = validate_remaining(task, source, prediction)
        with zipfile.ZipFile(checker_archive) as official:
            for script in ('format_checker.py', checker):
                if official.read(script) != (data / 'official_checkers' / script).read_bytes():
                    raise ValueError('Official checker source changed')
        proc = subprocess.run([sys.executable, str((data / 'official_checkers' / checker).resolve()),
                               str(source.resolve()), filename], cwd=folder.resolve(), capture_output=True, text=True, timeout=90)
        if proc.returncode or 'Format Check Success!' not in proc.stdout:
            raise ValueError('Official format checker failed: ' + task + proc.stdout[-500:] + proc.stderr[-500:])
        payload[filename] = prediction.read_bytes()
        checks.append({**check, 'official_checker_passed': True, 'dev_metric': metric,
                       'dev_diagnostics': diagnostics, 'test_diagnostics': test_diagnostics,
                       'adapter_sha256': proof['checkpoint_sha256'], 'selected_epoch': metadata['selected_epoch']})
    if not checks:
        raise ValueError('No dev-approved improvement; do not submit baseline again')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError('Refuse to overwrite an existing submission ZIP')
    with zipfile.ZipFile(output, 'w') as archive:
        for name, value in sorted(payload.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, value)
    changed = {item['filename'] for item in checks}
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or sorted(archive.namelist()) != sorted(old):
            raise ValueError('ZIP integrity failed')
        if any(archive.read(name) != value for name, value in old.items() if name not in changed):
            raise ValueError('Unselected task predictions changed')
    if output.stat().st_size > 100 * 1024 * 1024:
        raise ValueError('Submission exceeds Tianchi 100 MB limit')
    result = {'status': 'prepared_not_submitted', 'model': MODEL, 'organization': 'Haopeng',
              'base_job_id': 50338, 'base_archive_sha256': BASE_SHA,
              'filename': output.name, 'archive_sha256': sha256(output), 'archive_bytes': output.stat().st_size,
              'task_ids': list(range(90, 109)), 'metric_count': 19, 'file_count': 18,
              'replaced_count': len(checks), 'unchanged_files_byte_identical': True,
              'unchanged_file_sha256': {n: hashlib.sha256(v).hexdigest() for n, v in old.items() if n not in changed},
              'checks': checks, 'source_manifest_sha256': sha256(data / 'source_manifest.json'),
              'official_checker_archive_sha256': sha256(checker_archive)}
    write_json(reports / 'submission_manifest.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('project', 'artifacts', 'output', 'reports'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.project, args.artifacts, args.output, args.reports)
    print(json.dumps({k: result[k] for k in ('model', 'filename', 'archive_sha256', 'replaced_count')}, ensure_ascii=False))
