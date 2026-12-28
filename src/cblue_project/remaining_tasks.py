"""Train-only lexical models for the six remaining CBLUE3 tasks.

Development labels select hyperparameters only. Test input never supplies targets.
Structured retrieval aligns spans to the new source instead of copying foreign entities.
"""
import copy
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def read_records(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def dump_records(path, rows, jsonl=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    else:
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def set_f1(predictions, gold):
    tp = p = g = 0
    for ps, gs in zip(predictions, gold):
        a, b = set(ps), set(gs)
        tp += len(a & b); p += len(a); g += len(b)
    return {"micro_f1": 2*tp/max(1, p+g), "precision": tp/max(1,p),
            "recall": tp/max(1,g), "tp": tp, "predicted": p, "gold": g}


class CharacterRetriever:
    """Fit vocabulary and IDF exclusively on the declared training corpus."""
    def __init__(self, texts, ngram_range=(1, 3), min_df=1):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=ngram_range,
                                          sublinear_tf=True, min_df=min_df,
                                          max_features=250000, dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform(texts)

    def nearest(self, texts, k=5, batch_size=64):
        all_ids, all_scores = [], []
        k = min(k, self.matrix.shape[0])
        for start in range(0, len(texts), batch_size):
            q = self.vectorizer.transform(texts[start:start+batch_size])
            sims = (q @ self.matrix.T).toarray()
            ids = np.argpartition(-sims, k-1, axis=1)[:, :k]
            values = np.take_along_axis(sims, ids, axis=1)
            for row, scores in zip(ids, values):
                order = np.lexsort((row, -scores))
                all_ids.append(row[order].tolist()); all_scores.append(scores[order].tolist())
        return all_ids, all_scores


class SpanAligner:
    def __init__(self, old, new, map_subject=False):
        self.old, self.new = old, new
        self.map_subject = map_subject
        self.blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
        self.opcodes = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()

    def locate(self, value, start=None):
        if not isinstance(value, str) or not value:
            return None
        if self.map_subject and '@' in self.old and '@' in self.new and value==self.old.split('@',1)[0]:
            subject=self.new.split('@',1)[0]
            if subject:return 0,len(subject),subject
        if start is None:
            start = self.old.find(value)
        if start < 0:
            return None
        end = start + len(value)
        # Exact occurrences are disambiguated by their aligned position.
        hits = []
        pos = self.new.find(value)
        while pos >= 0:
            hits.append(pos); pos = self.new.find(value, pos+1)
        estimate = start*len(self.new)/max(1,len(self.old))
        for a,b,n in self.blocks:
            if a <= start < a+n:
                estimate = b+start-a; break
        if hits:
            a = min(hits, key=lambda x:(abs(x-estimate), x))
            return a,a+len(value),value
        # Replace a whole aligned edit only when both boundaries coincide.
        for tag,a,b,c,d in self.opcodes:
            if tag == "replace" and a == start and b == end and 0 < d-c <= max(48, 3*len(value)):
                return c,d,self.new[c:d]
        return None

    def mention(self, item):
        found = self.locate(item.get("mention", ""), item.get("start_idx"))
        if found is None: return None
        a,b,value=found
        result={**item,"mention":value,"start_idx":a,"end_idx":b}
        return result


def align_causal(relation, aligner):
    head = aligner.mention(relation["head"])
    if head is None: return None
    if relation["relation"] == 2:
        tail = align_causal(relation["tail"], aligner)
        if tail is None:return None
        tail["type"]="relation"
    else:
        tail=aligner.mention(relation["tail"])
        if tail is None:return None
        tail["type"]="mention"
    return {"head":head,"relation":relation["relation"],"tail":tail}


def valid_tree(tree):
    slots=1
    for node in tree:
        if slots<=0 or node.get("role") not in ("C","D"):return False
        slots-=1
        if node["role"]=="C":slots+=2
    return slots==0


def align_tree(tree, aligner):
    result=copy.deepcopy(tree)
    for node in result:
        triples=[]
        for subject,rel,obj in node["triples"]:
            # Some training triples use implicit generic subjects.
            sub=aligner.locate(subject)
            val=aligner.locate(obj)
            if val is not None and (sub is not None or subject not in aligner.old):
                triples.append([sub[2] if sub else subject,rel,val[2]])
        node["triples"]=triples
        if not triples:node["logical_rel"]="null"
    if not valid_tree(result):raise ValueError("Invalid retrieved tree")
    return result


class StructuredRetriever:
    def __init__(self, rows, task, ngram_range=(1,3), map_subject=False):
        self.rows=rows;self.task=task
        self.map_subject=map_subject
        self.index=CharacterRetriever([r["text"] for r in rows],ngram_range)

    def predict(self, rows, k=1):
        neighbors,_=self.index.nearest([r["text"] for r in rows],max(5,k))
        result=[]
        for row,ids in zip(rows,neighbors):
            if self.task=="text2dt":
                tree=align_tree(self.rows[ids[0]]["tree"],SpanAligner(self.rows[ids[0]]["text"],row["text"],
                    map_subject=getattr(self,'map_subject',False)))
                result.append({"text":row["text"],"tree":tree})
            elif self.task=="causal":
                relations={}
                for idx in ids[:k]:
                    source=self.rows[idx];aligner=SpanAligner(source["text"],row["text"])
                    for relation in source["relation_of_mention"]:
                        aligned=align_causal(relation,aligner)
                        if aligned is not None:relations[canonical(aligned)]=aligned
                result.append({"text":row["text"],"relation_of_mention":list(relations.values())})
            else:raise ValueError(self.task)
        return result


class EventLexicon:
    """Learn event phrases and attribute associations from annotated train records."""
    def __init__(self, rows):
        self.events=defaultdict(Counter)
        for row in rows:
            for event in row["event"]:
                self.events[event["core_name"]][canonical(event)]+=1
        self.prefix=defaultdict(list)
        for core in self.events:
            if core:self.prefix[core[0]].append(core)

    def predict(self, rows, longest=True):
        result=[]
        for row in rows:
            text=row["text"];hits=[]
            for a,ch in enumerate(text):
                for core in self.prefix.get(ch,[]):
                    if text.startswith(core,a):hits.append((a,a+len(core),core))
            selected=[]
            for a,b,core in sorted(hits,key=lambda x:(-(x[1]-x[0]),x[0],x[2])):
                if longest and any(c<=a and b<=d for c,d,_ in selected):continue
                selected.append((a,b,core))
            events={}
            for a,b,core in sorted(selected):
                candidates=self.events[core]
                # Preserve a known clinical attribute only when it occurs in this clause.
                left=max(text.rfind('。',0,a),text.rfind('；',0,a),text.rfind('，',0,a))+1
                stops=[p for sep in '。；，' if (p:=text.find(sep,b))>=0]
                right=min(stops) if stops else len(text)
                clause=text[left:right]
                event=json.loads(candidates.most_common(1)[0][0])
                for key in ('character','anatomy_list'):
                    labels=Counter()
                    for enc,n in candidates.items():
                        for v in json.loads(enc)[key]:
                            if v and v in clause:labels[v]+=n
                    event[key]=sorted(labels,key=lambda v:(-labels[v],v))
                context=text[max(left,a-10):a]
                if any(x in context for x in ('否认','未见','没有','无明显','无')):event['tendency']='否定'
                elif any(x in context for x in ('可能','疑似','考虑','待排')):event['tendency']='不确定'
                else:event['tendency']=''
                events[canonical(event)]=event
            result.append({'id':row['id'],'text':text,'event':list(events.values())})
        return result


class RelationLexicon:
    """Candidate extraction and supervised relation classification for CMeIE-V2."""
    def __init__(self):
        self.entities=set();self.prefix=defaultdict(list);self.pair_rel=defaultdict(Counter)
        self.types=defaultdict(Counter)

    def mentions(self,text):
        found=[]
        for a,ch in enumerate(text):
            for entity in self.prefix.get(ch,[]):
                if text.startswith(entity,a):found.append((a,a+len(entity),entity))
        return sorted(set(found))

    @staticmethod
    def feature(text,sub,obj):
        a,b,s=sub;c,d,o=obj
        left=min(a,c);right=max(b,d)
        # Entity-marked contexts preserve argument order and nearby relation cues.
        marks=[(a,'主体开始'),(b,'主体结束'),(c,'客体开始'),(d,'客体结束')]
        chunk=text[max(0,left-24):min(len(text),right+24)]
        origin=max(0,left-24)
        for p,tag in sorted(marks,reverse=True):chunk=chunk[:p-origin]+'【'+tag+'】'+chunk[p-origin:]
        return chunk+' 主体'+s+' 客体'+o+(' 正序' if a<c else ' 逆序')

    def candidates(self,row,cap=192):
        entities=self.mentions(row['text']);pairs=[]
        for s in entities:
            for o in entities:
                if s[2]==o[2] or max(s[0],o[0])<min(s[1],o[1]):continue
                distance=min(abs(o[0]-s[1]),abs(s[0]-o[1]))
                if distance<=110:pairs.append((distance,s,o))
        pairs.sort(key=lambda p:(0 if (p[1][2],p[2][2]) in self.pair_rel else 1,p[0],p[1],p[2]))
        return [(s,o) for _,s,o in pairs[:cap]]

    def fit(self,rows,seed=42):
        from sklearn.svm import LinearSVC
        rng=np.random.default_rng(seed)
        for row in rows:
            for spo in row['spo_list']:
                s,o,r=spo['subject'],spo['object']['@value'],spo['predicate']
                self.entities.update((s,o));self.pair_rel[s,o][r]+=1
                self.types[r][canonical({'subject_type':spo.get('subject_type',''),
                                         'object_type':spo.get('object_type',{'@value':''})})]+=1
        for value in sorted(self.entities):
            if value:self.prefix[value[0]].append(value)
        texts=[];labels=[]
        for row in rows:
            text=row['text'];gold={}
            for spo in row['spo_list']:
                s,o,r=spo['subject'],spo['object']['@value'],spo['predicate']
                a,c=text.find(s),text.find(o)
                if a>=0 and c>=0 and s!=o:
                    texts.append(self.feature(text,(a,a+len(s),s),(c,c+len(o),o)));labels.append(r)
                    gold[s,o]=r
            negatives=[(s,o) for s,o in self.candidates(row) if (s[2],o[2]) not in gold]
            if len(negatives)>max(4,2*len(gold)):
                indices=rng.choice(len(negatives),max(4,2*len(gold)),replace=False)
                negatives=[negatives[int(i)] for i in indices]
            for s,o in negatives:texts.append(self.feature(text,s,o));labels.append('__NONE__')
        self.vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True,
                                        min_df=2,max_features=180000,dtype=np.float32)
        x=self.vectorizer.fit_transform(texts)
        self.classifier=LinearSVC(C=1.,class_weight=None,dual='auto',random_state=seed,max_iter=3000)
        self.classifier.fit(x,labels)
        self.training_examples=len(labels);self.training_labels=dict(Counter(labels))
        return self

    def predict(self,rows,threshold=0.):
        classes=self.classifier.classes_;none=int(np.flatnonzero(classes=='__NONE__')[0])
        result=[]
        for offset in range(0,len(rows),64):
            batch=rows[offset:offset+64];pairs=[self.candidates(r) for r in batch]
            features=[self.feature(row['text'],s,o) for row,ps in zip(batch,pairs) for s,o in ps]
            if features:
                scores=self.classifier.decision_function(self.vectorizer.transform(features));cursor=0
            for row,ps in zip(batch,pairs):
                out={}
                for s,o in ps:
                    values=scores[cursor];cursor+=1
                    positive=values.copy();positive[none]=-np.inf;idx=int(positive.argmax())
                    if positive[idx]-values[none]<=threshold:continue
                    rel=str(classes[idx]);types=json.loads(self.types[rel].most_common(1)[0][0])
                    spo={'subject':s[2],'predicate':rel,'object':{'@value':o[2]},**types}
                    out[canonical(spo)]=spo
                result.append({'text':row['text'],'spo_list':list(out.values())})
        return result


def relation_keys(row):
    return {(s['subject'],s['predicate'],s['object']['@value']) for s in row['spo_list']}
