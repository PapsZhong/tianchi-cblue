"""Fetch the pinned Qwen base and verify every file against publisher hashes."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def verified(path, record):
    if not path.is_file() or path.stat().st_size != record['size']:
        return False
    large = record.get('lfs')
    digest = hashlib.sha256() if large else hashlib.sha1()
    if not large:
        digest.update(('blob ' + str(record['size']) + '\0').encode())
    with path.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == (large['sha256'] if large else record['blobId'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/reports/iteration_20261118/pretrained_source.json'))
    parser.add_argument('--output', type=Path, default=Path('models/Qwen3-4B-Instruct-2507'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest['model_id'] != 'Qwen/Qwen3-4B-Instruct-2507' or manifest['revision'] != 'cdbee75f17c01a7cc42f958dc650907174af0554':
        raise ValueError('Unexpected model or revision')
    for record in manifest['files']:
        filename = record['rfilename']
        if Path(filename).name != filename:
            raise ValueError('Unexpected nested model path')
        path = args.output / filename
        if not verified(path, record) and not args.verify_only:
            hf_hub_download(manifest['model_id'], filename, revision=manifest['revision'], local_dir=args.output)
        if not verified(path, record):
            raise ValueError('Publisher fingerprint mismatch: ' + filename)
        print(json.dumps({'filename': filename, 'content_hash_verified': True}), flush=True)
    if not args.verify_only:
        manifest['origin'] = 'pinned Hugging Face revision; every publisher content hash verified'
        (args.output / 'source_model.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
