"""Train-only response retrieval and corpus-based medical search baselines."""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize
from scipy import sparse

from .remaining_tasks import CharacterRetriever


def history_text(history, mode='recent'):
    if mode=='full':return '\n'.join(history)
    return '\n'.join(history[:1]+history[-4:])


class DialogueRetriever:
    def __init__(self, dialogs):
        self.examples=[]
        for dialog in dialogs:
            history=[]
            for turn in dialog:
                if turn['id']=='Doctor' and history and turn['Sentence'].strip():
                    self.examples.append({'history':list(history),'output':turn['Sentence']})
                role='医生' if turn['id']=='Doctor' else '患者'
                history.append(role+'：'+turn['Sentence'])
        self.index=CharacterRetriever([history_text(x['history']) for x in self.examples],
                                       ngram_range=(1,3),min_df=2)
        self.last=self.index.vectorizer.transform([x['history'][-1] for x in self.examples])

    def predict(self, rows, recent_weight=.35):
        result=[]
        for start in range(0,len(rows),32):
            batch=rows[start:start+32]
            full=self.index.vectorizer.transform([history_text(x['history']) for x in batch])
            last=self.index.vectorizer.transform([x['history'][-1] for x in batch])
            scores=((1-recent_weight)*(full@self.index.matrix.T)+recent_weight*(last@self.last.T)).toarray()
            ids=scores.argmax(axis=1)
            for i,(row,idx) in enumerate(zip(batch,ids)):
                out={'output':self.examples[int(idx)]['output']}
                if 'id' in row:out['id']=row['id']
                result.append(out)
        return result


def read_tsv(path):
    rows=[]
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                parts=line.rstrip('\r\n').split('\t',1)
                # The official test ID template ends in "3000    ". Its
                # checker strips surrounding whitespace before comparing IDs.
                rows.append((parts[0].strip(),parts[1] if len(parts)>1 else ''))
    return rows


class CorpusRetriever:
    """Hashed character TF-IDF index over the organizer's permitted retrieval corpus.

    All document IDs remain strings. The matrix is sparse; only a bounded query
    batch is materialized. Known train query labels provide a second retrieval index.
    """
    def __init__(self, corpus, train_queries, train_labels):
        self.ids=[r[0] for r in corpus]
        self.hashing=HashingVectorizer(analyzer='char',ngram_range=(1,2),n_features=2**20,
                                      alternate_sign=False,norm=None,dtype=np.float32)
        self.tfidf=TfidfTransformer(sublinear_tf=True)
        blocks=[]
        for i in range(0,len(corpus),10000):
            blocks.append(self.hashing.transform([r[1] for r in corpus[i:i+10000]]))
        self.matrix=self.tfidf.fit_transform(sparse.vstack(blocks,format='csr'))
        # Columns as CSR provide fast sparse query-by-document multiplication.
        self.matrix_t=self.matrix.T.tocsr();del self.matrix
        self.train_labels=dict(train_labels)
        self.train_ids=[r[0] for r in train_queries]
        self.query_index=CharacterRetriever([r[1] for r in train_queries],ngram_range=(1,3),min_df=2)

    def predict(self, queries, train_weight=0.):
        output=[]
        if train_weight:
            qids,qscores=self.query_index.nearest([r[1] for r in queries],k=10)
        for start in range(0,len(queries),8):
            batch=queries[start:start+8]
            x=self.tfidf.transform(self.hashing.transform([r[1] for r in batch]))
            scores=(x@self.matrix_t).toarray()
            for bi,(qid,text) in enumerate(batch):
                values=scores[bi]
                best=np.argpartition(-values, min(99,len(values)-1))[:100]
                candidates={self.ids[int(j)]:float(values[j]) for j in best}
                if train_weight:
                    for idx,sim in zip(qids[start+bi],qscores[start+bi]):
                        docs=self.train_labels.get(self.train_ids[idx],'').split(',')
                        for doc in docs:
                            if doc:candidates[doc]=max(candidates.get(doc,0.),train_weight*sim)
                ranked=sorted(candidates,key=lambda k:(-candidates[k],k))[:10]
                output.append((qid,ranked))
        return output


def reciprocal_rank_at_10(documents, relevant):
    return next((1.0 / rank for rank, doc in enumerate(documents[:10], 1)
                 if doc in relevant), 0.0)


def mrr(predictions, gold):
    """Average reciprocal rank over all queries, scoring ranks beyond ten as zero."""
    gold = dict(gold)
    return float(np.mean([reciprocal_rank_at_10(docs, set(gold[qid].split(',')))
                          for qid, docs in predictions]))


def tokenize_ir_batch(texts):
    import jieba
    jieba.setLogLevel(40)
    return [' '.join(t.lower() for t in jieba.cut(text) if t.strip() and any(c.isalnum() for c in t)) for text in texts]


class BM25Retriever:
    """Sparse BM25 over segmented official corpus, without query/gold leakage."""
    def __init__(self,ids,tokenized,k1=1.2,b=.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.ids=ids;self.k1=k1;self.b=b
        self.vectorizer=CountVectorizer(analyzer=str.split,min_df=2,max_features=400000,dtype=np.float32)
        tf=self.vectorizer.fit_transform(tokenized).tocsr()
        n=tf.shape[0];dl=np.asarray(tf.sum(axis=1)).ravel()
        df=np.bincount(tf.indices,minlength=tf.shape[1])
        idf=np.log1p((n-df+.5)/(df+.5)).astype(np.float32)
        norm=k1*(1-b+b*dl/max(float(dl.mean()),1.))
        tf.data=(tf.data*(k1+1)/(tf.data+np.repeat(norm,np.diff(tf.indptr))))*idf[tf.indices]
        self.matrix_t=tf.T.tocsr()

    def predict(self,queries):
        output=[]
        for start in range(0,len(queries),8):
            batch=queries[start:start+8]
            encoded=self.vectorizer.transform(tokenize_ir_batch([s for _,s in batch]))
            encoded.data[:]=1.
            scores=(encoded@self.matrix_t).toarray()
            for (qid,_),values in zip(batch,scores):
                indices=np.argpartition(-values,9)[:10]
                ids=sorted(indices,key=lambda x:(-values[x],self.ids[int(x)]))
                output.append((qid,[self.ids[int(i)] for i in ids]))
        return output
