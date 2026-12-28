"""Dense bi-encoder retrieval for KUAKE-IR with hard negatives and BM25 hybrid."""
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .data import sha256, write_json
from .medical_retrieval import mrr, read_tsv, tokenize_ir_batch


def weights_path(base):
    base = Path(base)
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (base / name).exists():
            return base / name
    raise FileNotFoundError("No weight file in " + str(base))


class BiEncoder(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(base))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1), dim=-1)


@torch.no_grad()
def embed(model, tokenizer, texts, device, max_length, batch_size=384):
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[start:start + batch_size], truncation=True, max_length=max_length,
                           padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            vectors = model(inputs["input_ids"], inputs["attention_mask"]).float()
        chunks.append(vectors.half().cpu())
    return torch.cat(chunks).numpy()


@torch.no_grad()
def topk_scores(query_matrix, corpus_matrix, device, topk=100, query_chunk=256, corpus_chunk=200000):
    """Exact top-k corpus indices per query over L2-normalised fp16 embeddings."""
    queries = torch.from_numpy(query_matrix).to(device)
    best_values = torch.full((len(query_matrix), topk), -2.0)
    best_indices = torch.zeros((len(query_matrix), topk), dtype=torch.long)
    for start in range(0, corpus_matrix.shape[0], corpus_chunk):
        block = torch.from_numpy(corpus_matrix[start:start + corpus_chunk]).to(device)
        for qstart in range(0, len(queries), query_chunk):
            end = min(qstart + query_chunk, len(queries))
            scores = queries[qstart:end] @ block.T
            values, indices = torch.topk(scores, min(topk, scores.shape[1]), dim=1)
            merged_values = torch.cat([best_values[qstart:end], values.cpu()], dim=1)
            merged_indices = torch.cat([best_indices[qstart:end], (indices + start).cpu()], dim=1)
            keep = torch.topk(merged_values, topk, dim=1)
            best_values[qstart:end] = keep.values
            best_indices[qstart:end] = torch.gather(merged_indices, 1, keep.indices)
        del block
        torch.cuda.empty_cache()
    return best_values.numpy(), best_indices.numpy()


def fit(source, base, output, *, bm25_model=None, epochs_a=2, epochs_b=1, batch_size=128,
        learning_rate=2e-5, query_length=48, doc_length=192, seed=42, memory_fraction=.5):
    source, output = Path(source), Path(output)
    if (output / "checkpoint").exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = BiEncoder(base).to(device)
    corpus = read_tsv(source / "corpus.tsv")
    corpus_ids = [row[0] for row in corpus]
    doc_text = dict(corpus)
    train_labels = {qid: ids for qid, ids in read_tsv(source / "KUAKE-IR_train.tsv")}
    train_pairs = [(qid, text, [d for d in train_labels.get(qid, "").split(",") if d])
                   for qid, text in read_tsv(source / "KUAKE-IR_train_query.txt")]
    train_pairs = [row for row in train_pairs if row[2]]
    dev = read_tsv(source / "KUAKE-IR_dev_query.txt")
    dev_gold = read_tsv(source / "KUAKE-IR_dev.tsv")
    test = read_tsv(source / "KUAKE-IR_test.query.txt")
    print({"device": device, "corpus": len(corpus), "train_pairs": len(train_pairs)}, flush=True)
    history = []

    def encode(texts, max_length):
        return embed(model, tokenizer, texts, device, max_length)

    def train_stage(pairs, epochs, stage, hard_map=None):
        optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
        total = epochs * (len(pairs) // batch_size + 1)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda step: min(1., (step + 1) / max(1., total * .1)) *
                                max(0., (total - step) / max(1., total * .9)))
        model.train()
        for epoch in range(1, epochs + 1):
            order = np.random.permutation(len(pairs))
            losses = []
            for start in range(0, len(order), batch_size):
                chosen = [pairs[i] for i in order[start:start + batch_size]]
                queries = tokenizer([p[1] for p in chosen], truncation=True, max_length=query_length,
                                    padding=True, return_tensors="pt")
                positives = tokenizer([doc_text[p[2][0]] for p in chosen], truncation=True,
                                      max_length=doc_length, padding=True, return_tensors="pt")
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    q_vectors = model(queries["input_ids"].to(device), queries["attention_mask"].to(device))
                    p_vectors = model(positives["input_ids"].to(device), positives["attention_mask"].to(device))
                    scores = q_vectors @ p_vectors.T
                    if hard_map:
                        negatives = tokenizer([doc_text[hard_map[p[0]][(epoch + offset) % len(hard_map[p[0]])]]
                                               for offset, p in enumerate(chosen)], truncation=True,
                                              max_length=doc_length, padding=True, return_tensors="pt")
                        n_vectors = model(negatives["input_ids"].to(device), negatives["attention_mask"].to(device))
                        scores = torch.cat([scores, (q_vectors * n_vectors).sum(-1, keepdim=True)], dim=1)
                    labels = torch.arange(len(chosen), device=device)
                    loss = torch.nn.functional.cross_entropy(scores / 0.05, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step()
                schedule.step()
                losses.append(float(loss.detach()))
            record = {"stage": stage, "epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                      "seconds": round(time.time() - started)}
            history.append(record)
            write_json(output / "history.json", history)
            print(record, flush=True)
        del optim

    train_stage(train_pairs, epochs_a, "A")
    checkpoint = output / "checkpoint"
    model.encoder.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    write_json(output / "history.json", history)

    # Mine hard negatives from the stage-A embedding space; never pick gold documents.
    corpus_matrix = encode([row[1] for row in corpus], doc_length)
    query_matrix = encode([row[1] for row in train_pairs], query_length)
    _, indices = topk_scores(query_matrix, corpus_matrix, device, topk=8)
    hard_map = {}
    for row, (qid, _, golds) in enumerate(train_pairs):
        gold = set(golds)
        picked = [corpus_ids[int(i)] for i in indices[row] if corpus_ids[int(i)] not in gold]
        if picked:
            hard_map[qid] = picked[:2]
    del query_matrix, indices
    write_json(output / "hard_negative_mining.json", {"queries": len(hard_map), "mined_topk": 8,
                                                      "kept_per_query": 2,
                                                      "corpus_sha256": sha256(source / "corpus.tsv")})
    print({"hard_negative_queries": len(hard_map), "seconds": round(time.time() - started)}, flush=True)

    train_stage(train_pairs, epochs_b, "B", hard_map)
    model.encoder.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    write_json(output / "training_config.json", {"seed": seed, "epochs_stage_a": epochs_a,
                                                 "epochs_stage_b": epochs_b, "batch_size": batch_size,
                                                 "learning_rate": learning_rate, "temperature": 0.05,
                                                 "query_length": query_length, "doc_length": doc_length,
                                                 "base_model": str(base),
                                                 "base_model_sha256": sha256(weights_path(base))})
    corpus_matrix = encode([row[1] for row in corpus], doc_length)
    np.save(output / "corpus_embeddings.npy", corpus_matrix)

    def dense_topk(rows, topk=100):
        matrix = encode([row[1] for row in rows], query_length)
        _, indices = topk_scores(matrix, corpus_matrix, device, topk=topk)
        return [[corpus_ids[int(i)] for i in row] for row in indices]

    dev_dense = dense_topk(dev)
    dense_mrr = mrr([(row[0], docs) for row, docs in zip(dev, dev_dense)], dev_gold)
    print({"dev_dense_mrr_at_10": dense_mrr, "seconds": round(time.time() - started)}, flush=True)

    # Reference top-10 with the training model for the cold-reload check.
    check = dev[:128]
    reference_matrix = encode([row[1] for row in check], query_length)
    _, reference = topk_scores(reference_matrix, corpus_matrix, device, topk=10)
    reference_ids = [[corpus_ids[int(i)] for i in row] for row in reference]
    del reference, reference_matrix

    hybrid = None
    sparse = None
    if bm25_model and Path(bm25_model).exists():
        sparse = joblib.load(bm25_model)
        bm25_lists = bm25_rank(sparse, [row[1] for row in dev])
        candidates = []
        for alpha in (0., .25, .5, .75, 1.):
            fused = fuse(dev_dense, bm25_lists, alpha)
            score = mrr([(row[0], docs) for row, docs in zip(dev, fused)], dev_gold)
            candidates.append({"alpha": alpha, "mrr_at_10": score})
            print({"alpha": alpha, "dev_mrr_at_10": score}, flush=True)
        best = max(candidates, key=lambda item: item["mrr_at_10"])
        hybrid = {"selected": best, "candidates": candidates, "bm25_joblib": str(bm25_model)}
    selected_mrr = hybrid["selected"]["mrr_at_10"] if hybrid else dense_mrr
    write_json(output / "metadata.json", {"model_type": "macbert_dense_biencoder",
                                          "dense_mrr_at_10": dense_mrr, "hybrid": hybrid,
                                          "fit_split": "train", "selection_split": "dev",
                                          "hard_negatives_per_query": 2})
    write_json(output / "data_audit.json", {"data_origin": "authenticated_tianchi_download",
                                            "fit_split": "train", "corpus_count": len(corpus),
                                            "corpus_sha256": sha256(source / "corpus.tsv"),
                                            "train_query_sha256": sha256(source / "KUAKE-IR_train_query.txt"),
                                            "train_label_sha256": sha256(source / "KUAKE-IR_train.tsv"),
                                            "test_labels_used": False})

    del model
    torch.cuda.empty_cache()
    model = BiEncoder(output / "checkpoint").to(device)
    verify_matrix = embed(model, tokenizer, [row[1] for row in check], device, query_length)
    _, verify = topk_scores(verify_matrix, corpus_matrix, device, topk=10)
    rebuilt = [[corpus_ids[int(i)] for i in row] for row in verify]
    if rebuilt != reference_ids:
        raise ValueError("Cold checkpoint reload changed dense rankings")
    write_json(output / "restore_verification.json", {"dev_top10_identical": True, "rows": len(check)})

    test_dense = dense_topk(test)
    selected_alpha = hybrid["selected"]["alpha"] if hybrid else 1.
    if selected_alpha < 1.:
        test_dense = fuse(test_dense, bm25_rank(sparse, [row[1] for row in test]), selected_alpha)
    ranked = [docs[:10] for docs in test_dense]
    path = output / "KUAKE-IR_test.tsv"
    path.write_text("".join(q + "\t" + ",".join(ids) + "\n" for (q, _), ids in zip(test, ranked)), encoding="utf-8")
    (output / "dev_predictions.tsv").write_text(
        "".join(q + "\t" + ",".join(docs[:10]) + "\n" for (q, _), docs in zip(dev, dev_dense)), encoding="utf-8")
    write_json(output / "metrics.json", {"evaluation_split": "dev", "selected": {"mrr_at_10": selected_mrr},
                                         "dense_mrr_at_10": dense_mrr,
                                         "duration_seconds": time.time() - started})
    print({"completed": True, "dev_mrr_at_10": selected_mrr, "seconds": round(time.time() - started)}, flush=True)


def bm25_rank(sparse, texts, topk=100, batch=64):
    import numpy as np
    lists = []
    for start in range(0, len(texts), batch):
        encoded = sparse.vectorizer.transform(tokenize_ir_batch(texts[start:start + batch]))
        encoded.data[:] = 1.
        scores = (encoded @ sparse.matrix_t).toarray()
        for offset in range(scores.shape[0]):
            order = np.argsort(-scores[offset])[:topk]
            lists.append([(sparse.ids[int(i)], float(scores[offset][int(i)])) for i in order])
    return lists


def fuse(dense_lists, bm25_lists, alpha):
    fused = []
    for dense_docs, bm25_docs in zip(dense_lists, bm25_lists):
        peak = max((score for _, score in bm25_docs), default=1.) or 1.
        dense_scores = {doc: alpha * weight for doc, weight in
                        zip(dense_docs, np.linspace(1., 0., len(dense_docs)))}
        for doc, score in bm25_docs:
            dense_scores[doc] = dense_scores.get(doc, 0.) + (1 - alpha) * score / peak
        ranked = sorted(dense_scores, key=lambda key: (-dense_scores[key], key))[:100]
        fused.append(ranked)
    return fused
