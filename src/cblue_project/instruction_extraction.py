"""Grounded structured extraction for the 2026-11-18 instruction-model iteration."""
import copy
import contextlib
import io
import itertools
import json
from pathlib import Path
import re
import sys

from .remaining_tasks import read_records, canonical, valid_tree, set_f1
from .causal_linker import relation_key

TASK_NAMES={'text2dt':'Text2DT','cdee':'CHIP-CDEE','causal':'CMedCausal'}
TREE_RELATIONS={'临床表现','治疗药物','用法用量','治疗方案','禁用药物','基本情况'}
SYSTEM='你是中文医疗文本信息抽取模型。只输出要求的JSON数组，不输出解释、Markdown或思考过程。所有信息以给定原文为依据。'
INSTRUCTIONS={
 'text2dt':('把原文转为诊疗决策树的前序节点数组。每个节点格式为[角色,逻辑关系,三元组数组]，例如["C","and",[["患者","临床表现","发热"]]]。'
 '角色C是条件节点且必须有左、右两个子节点，角色D是决策叶节点。逻辑关系仅用and、or、null；单个或空三元组用null。'
 '每个三元组为[主体,关系,客体]，关系仅限临床表现、治疗药物、用法用量、治疗方案、禁用药物、基本情况。'
 '保留条件分支、并且或或者关系和原文实体。没有决策内容的分支使用["D","null",[]]。'),
 'cdee':('抽取原文的临床发现事件。输出事件数组，每个事件格式为[核心词,倾向,性状数组,解剖部位数组]，'
 '例如[["结节","",["多发"],["右肺"]]]。倾向仅用空字符串（肯定或无明确否定）、否定、不确定。'
 '核心词表示临床发现，性状与部位归属对应的事件；不要漏掉阴性发现。'),
 'causal':('抽取明确的医学因果、条件和上下位关系。输出关系数组，每条为[头实体原文片段,关系编号,尾实体原文片段或关系]。'
 '编号1表示因果，3表示上下位，2表示条件作用于一个完整关系。条件例子为["条件片段",2,["原因片段",1,"结果片段"]]。'
 '因果方向为原因到结果；实体必须是原文中的完整连续片段。不要添加原文没有的解释。')}


def prompt(task,row):
    return INSTRUCTIONS[task]+'\n原文：\n'+row['text']+'\nJSON：'


def target(task,row):
    if task=='text2dt':
        value=[[n['role'],n['logical_rel'],n['triples']] for n in row['tree']]
    elif task=='cdee':
        value=[[e['core_name'],e['tendency'] if e['tendency'] in ('否定','不确定') else '',
                sorted(set(e['character'])),sorted(set(e['anatomy_list']))] for e in row['event']]
    else:
        def compact(r):return [r['head']['mention'],r['relation'],compact(r['tail']) if r['relation']==2 else r['tail']['mention']]
        value=[compact(r) for r in row['relation_of_mention']]
    return json.dumps(value,ensure_ascii=False,separators=(',',':'))


def json_array(raw):
    value=raw.strip()
    if value.startswith('```'):
        value=re.sub(r'^```(?:json)?\s*','',value);value=re.sub(r'\s*```$','',value)
    if not value.startswith('['):raise ValueError('Expected JSON array')
    result,end=json.JSONDecoder().raw_decode(value)
    if value[end:].strip() or not isinstance(result,list):raise ValueError('Trailing text or wrong type')
    return result


def strings(value):
    if not isinstance(value,list) or any(not isinstance(x,str) for x in value):raise ValueError('Expected string list')
    return sorted({x.strip() for x in value if x.strip()})


def decode_tree(value):
    if not value or len(value)>63:raise ValueError('Empty/oversized decision tree')
    nodes=[];slots=1
    for item in value:
        if slots==0:break
        if isinstance(item,dict):role,logic,triples=item['role'],item['logical_rel'],item['triples']
        else:
            if not isinstance(item,list) or len(item)!=3:raise ValueError('Invalid tree node')
            role,logic,triples=item
        if role not in ('C','D') or logic not in ('and','or','null') or not isinstance(triples,list):raise ValueError('Invalid node type')
        clean=[]
        for triple in triples:
            if not isinstance(triple,list) or len(triple)!=3 or any(not isinstance(s,str) or not s.strip() for s in triple):raise ValueError('Invalid triple')
            if triple[1] not in TREE_RELATIONS:raise ValueError('Unknown tree relation')
            if triple not in clean:clean.append(triple)
        nodes.append({'role':role,'triples':clean,'logical_rel':logic if len(clean)>1 else 'null'})
        slots-=1
        if role=='C':slots+=2
    while slots:
        nodes.append({'role':'D','triples':[],'logical_rel':'null'});slots-=1
    if not valid_tree(nodes):raise ValueError('Invalid binary preorder tree')
    return nodes


def positions(text,mention):
    if not isinstance(mention,str) or not mention.strip():return []
    return [(m.start(),m.end()) for m in re.finditer(re.escape(mention.strip()),text)][:16]


def grounded_relation(text,value):
    if not isinstance(value,list) or len(value)!=3 or value[1] not in (1,2,3):return None
    h,kind,t=value
    if kind==2:
        if not isinstance(t,list) or len(t)!=3 or t[1] not in (1,3):return None
        names=[h,t[0],t[2]]
    else:names=[h,t]
    alternatives=[positions(text,name) for name in names]
    if any(not a for a in alternatives):return None
    candidates=list(itertools.product(*alternatives))
    def cost(spans):return (max(b for a,b in spans)-min(a for a,b in spans),tuple(spans))
    chosen=min(candidates,key=cost)
    def entity(s,tail=False):
        a,b=s;result={'mention':text[a:b],'start_idx':a,'end_idx':b}
        if tail:result['type']='mention'
        return result
    if kind==2:
        inner={'type':'relation','head':entity(chosen[1]),'relation':t[1],'tail':entity(chosen[2])}
        return {'head':entity(chosen[0]),'relation':2,'tail':inner}
    return {'head':entity(chosen[0]),'relation':kind,'tail':entity(chosen[1],True)}


def decode(task,row,raw,fallback):
    try:
        value=json_array(raw)
        if task=='text2dt':pred={'text':row['text'],'tree':decode_tree(value)}
        elif task=='cdee':
            events={}
            for item in value:
                if isinstance(item,dict):core,tendency,character,anatomy=item['core_name'],item['tendency'],item['character'],item['anatomy_list']
                else:
                    if not isinstance(item,list) or len(item)!=4:raise ValueError('Invalid event')
                    core,tendency,character,anatomy=item
                if not isinstance(core,str) or not core.strip() or tendency not in ('','否定','不确定'):raise ValueError('Invalid event core/tendency')
                event={'core_name':core.strip(),'tendency':tendency,'character':strings(character),'anatomy_list':strings(anatomy)}
                events[canonical(event)]=event
            pred={'id':row['id'],'text':row['text'],'event':list(events.values())}
        else:
            relations={}
            for item in value:
                r=grounded_relation(row['text'],item)
                if r is not None:relations[relation_key(r)]=r
            pred={'text':row['text'],'relation_of_mention':list(relations.values())}
        return pred,True
    except (ValueError,TypeError,KeyError,IndexError,RecursionError):return copy.deepcopy(fallback),False


def decode_all(task,rows,raw,fallback):
    if len(rows)!=len(raw) or len(raw)!=len(fallback):raise ValueError('Prediction lengths differ')
    pred=[];valid=0
    for row,text,old in zip(rows,raw,fallback):
        item,ok=decode(task,row,text,old);pred.append(item);valid+=ok
    return pred,{'raw_parse_success':valid,'count':len(rows),'raw_parse_success_rate':valid/max(1,len(rows)),'fallback_count':len(rows)-valid}


def event_key(e):return (e['core_name'],e['tendency'],tuple(sorted(set(e['character']))),tuple(sorted(set(e['anatomy_list']))))


def evaluate(task,pred,gold,data):
    if task=='cdee':return set_f1([[event_key(e) for e in r['event']] for r in pred],[[event_key(e) for e in r['event']] for r in gold])
    if task=='causal':
        result=set_f1([[relation_key(e) for e in r['relation_of_mention']] for r in pred],[[relation_key(e) for e in r['relation_of_mention']] for r in gold])
        per={}
        for kind in (1,2,3):per[str(kind)]=set_f1([[relation_key(e) for e in r['relation_of_mention'] if e['relation']==kind] for r in pred],[[relation_key(e) for e in r['relation_of_mention'] if e['relation']==kind] for r in gold])
        result['macro_f1']=sum(x['micro_f1'] for x in per.values())/3;result['per_relation']=per
        return result
    folder=Path(data)/'raw/Text2DT/evaluation';sys.path.insert(0,str(folder.resolve()))
    from Text2DT_eval import compute_score
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):compute_score(copy.deepcopy(gold),copy.deepcopy(pred))
    text=stream.getvalue()
    def number(pattern):return float(re.search(pattern+r'\s*([\d.eE+-]+)',text).group(1))
    return {'tree_level_score':number(r'Final score \(tree level score\):'),'triplet_f1':number(r'Triplet_F1\(三元组抽取F1\):'),
            'tree_accuracy':number(r'Tree_Acc\(树抽取准确率\):'),'official_output':text.strip()}


def union_events(a,b):
    result=[]
    for x,y in zip(a,b):
        if x['id']!=y['id']:raise ValueError('Event source IDs differ')
        values={event_key(e):e for e in x['event']+y['event']}
        result.append({**x,'event':list(values.values())})
    return result


def load_baselines(project,task):
    project=Path(project)
    if task=='text2dt':dev=read_records(project/'artifacts/alltasks_20261030/text2dt_generalized/dev_predictions.json')
    elif task=='causal':dev=read_records(project/'artifacts/alltasks_20261030/causal_macbert/dev_predictions.json')
    else:
        lexical=read_records(project/'artifacts/alltasks_20261030/cdee_lexical/dev_predictions.json')
        tagger=read_records(project/'artifacts/boost_20261102/cdee_tagger/dev_predictions.json')
        if len(tagger)!=len(lexical):raise ValueError('CDEE baseline row counts differ')
        tagger=[{**row,'event':events} for row,events in zip(lexical,tagger)]
        dev=union_events(lexical,tagger)
    import zipfile
    name=TASK_NAMES[task]+'_test.json'
    with zipfile.ZipFile(project/'submissions/cblue3_boost_v6_20261116.zip') as z:test=json.loads(z.read(name))
    return dev,test


def primary(task,metric):return metric[{'text2dt':'tree_level_score','cdee':'micro_f1','causal':'macro_f1'}[task]]


def blend_causal_relations(rows,lora,baseline,policy):
    """Use a single dev-selected source per relation type, fixed for all inputs."""
    if set(policy)!={'1','2','3'} or not set(policy.values())<={'lora','baseline'}:
        raise ValueError('Expected one valid source for each causal relation type')
    if len(rows)!=len(lora) or len(rows)!=len(baseline):raise ValueError('Causal ensemble row counts differ')
    output=[]
    for row,new,old in zip(rows,lora,baseline):
        if row['text']!=new['text'] or row['text']!=old['text']:raise ValueError('Causal ensemble source text/order differs')
        chosen={}
        for kind in (1,2,3):
            source=new if policy[str(kind)]=='lora' else old
            for relation in source['relation_of_mention']:
                if relation['relation']==kind:chosen[relation_key(relation)]=copy.deepcopy(relation)
        output.append({'text':row['text'],'relation_of_mention':list(chosen.values())})
    return output


def acceptable(task,metric,baseline,diagnostics):
    if diagnostics['raw_parse_success_rate']<.95:return False
    if primary(task,metric)<primary(task,baseline)+.005:return False
    if task=='text2dt' and metric['triplet_f1']<baseline['triplet_f1']-.005:return False
    if task=='causal' and metric['micro_f1']<baseline['micro_f1']-.01:return False
    return True
