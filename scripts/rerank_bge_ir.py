"""Rerank the v13 RRF pool with BAAI/bge-reranker-base."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cblue_project.data import sha256, write_json
from cblue_project.medical_retrieval import read_tsv, reciprocal_rank_at_10


def rerank(queries, pool, texts, model_path, *, depth=10, max_length=256):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
    # Group similar lengths to reduce padding while retaining each query/document association.
    pairs = [(qid, doc) for qid in queries for doc in pool[qid]]
    pairs.sort(key=lambda pair: len(texts[pair[1]]) + len(queries[pair[0]]))
    scored = {qid: {} for qid in queries}
    with torch.inference_mode():
        for i in range(0, len(pairs), 64):
            batch = pairs[i:i+64]
            inputs = tokenizer([queries[q] for q, _ in batch], [texts[d] for _, d in batch],
                               truncation=True, max_length=max_length, padding=True, return_tensors='pt').to('cuda')
            values = model(**inputs).logits[:, 0].float().cpu().tolist()
            for (q, d), value in zip(batch, values, strict=True):
                scored[q][d] = value
    return {q: sorted(ds, key=lambda d: (-scored[q][d], ds.index(d)))[:depth] for q, ds in pool.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pool', 'source', 'model', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--split', choices=['dev','test'], required=True)
    args = parser.parse_args()
    pool = json.loads(args.pool.read_text())
    name = 'KUAKE-IR_dev_query.txt' if args.split == 'dev' else 'KUAKE-IR_test.query.txt'
    queries = dict(read_tsv(args.source / name))
    assert queries.keys() == pool.keys() and all(len(set(ds)) == len(ds) == 40 for ds in pool.values())
    needed = {doc for docs in pool.values() for doc in docs}
    with (args.source/'corpus.tsv').open(encoding='utf-8-sig') as stream:
        texts = {}
        for line in stream:
            doc, text = line.rstrip('\r\n').split('\t', 1)
            if doc in needed:
                texts[doc] = text
    ranked = rerank(queries, pool, texts, args.model)
    if args.split == 'test':
        args.output.write_text(''.join(q+'\t'+','.join(ranked[q])+'\n' for q in queries))
        return
    gold = {q: set(docs.split(',')) for q, docs in read_tsv(args.source/'KUAKE-IR_dev.tsv')}
    assert gold.keys() == queries.keys()
    old = np.array([reciprocal_rank_at_10(pool[q], gold[q]) for q in queries])
    new = np.array([reciprocal_rank_at_10(ranked[q], gold[q]) for q in queries])
    delta = new-old
    bootstrap = np.random.default_rng(42).choice(delta, size=(3000,len(delta))).mean(axis=1)
    write_json(args.output, {'queries':len(queries),'baseline':float(old.mean()),'candidate':float(new.mean()),
                'gain':float(delta.mean()),'paired_95_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
                'improved':int((delta>0).sum()),'regressed':int((delta<0).sum()),
                'dev_pool_sha256':sha256(args.pool),'model':json.loads((args.model/'source_model.json').read_text())['revision']})
    print(args.output.read_text(),flush=True)


if __name__ == '__main__':
    main()
