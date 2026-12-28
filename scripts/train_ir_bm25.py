"""Fit a word BM25 comparator on the full permitted KUAKE-IR corpus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import joblib
from cblue_project.medical_retrieval import read_tsv,tokenize_ir_batch,BM25Retriever,mrr
from cblue_project.data import write_json,sha256

def main():
    p=argparse.ArgumentParser()
    for key in ['source','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'model.joblib').exists():raise ValueError('Use a new output')
    started=time.time();corpus=read_tsv(a.source/'corpus.tsv');cache=a.output/'segmented_corpus.txt'
    if not cache.exists():
        texts=[s for _,s in corpus];parts=[texts[i:i+1000] for i in range(0,len(texts),1000)]
        with ProcessPoolExecutor(max_workers=4) as pool,cache.open('w',encoding='utf-8') as out:
            for index,block in enumerate(pool.map(tokenize_ir_batch,parts,chunksize=1)):
                out.write('\n'.join(block)+'\n')
                if index%100==0:print({'tokenized_docs':min((index+1)*1000,len(texts)),'seconds':time.time()-started},flush=True)
    with cache.open() as f:model=BM25Retriever([r[0] for r in corpus],f)
    dev=read_tsv(a.source/'KUAKE-IR_dev_query.txt');gold=read_tsv(a.source/'KUAKE-IR_dev.tsv')
    pred=model.predict(dev);score=mrr(pred,gold)
    print({'dev_mrr_at_10':score,'seconds':time.time()-started},flush=True)
    (a.output/'dev_predictions.tsv').write_text(''.join(q+'\t'+','.join(ids)+'\n' for q,ids in pred))
    pred=model.predict(read_tsv(a.source/'KUAKE-IR_test.query.txt'))
    path=a.output/'KUAKE-IR_test.tsv';path.write_text(''.join(q+'\t'+','.join(ids)+'\n' for q,ids in pred))
    joblib.dump(model,a.output/'model.joblib',compress=3)
    write_json(a.output/'metadata.json',{'model_type':'jieba_sparse_bm25','selected':{'mrr_at_10':score},
        'fit_corpus':'organizer-provided retrieval corpus only','selection_split':'dev',
        'k1':1.2,'b':.75,'prediction_sha256':sha256(path),'model_sha256':sha256(a.output/'model.joblib')})
    write_json(a.output/'metrics.json',{'evaluation_split':'dev','selected':{'mrr_at_10':score},'duration_seconds':time.time()-started})
    write_json(a.output/'data_audit.json',{'data_origin':'authenticated_tianchi_download','corpus_count':len(corpus),
        'corpus_sha256':sha256(a.source/'corpus.tsv'),'dev_query_sha256':sha256(a.source/'KUAKE-IR_dev_query.txt'),
        'dev_label_sha256':sha256(a.source/'KUAKE-IR_dev.tsv'),'test_labels_used':False})
    print({'completed':True,'dev_mrr_at_10':score,'seconds':time.time()-started},flush=True)

if __name__=='__main__':main()
