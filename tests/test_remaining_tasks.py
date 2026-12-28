from cblue_project.remaining_tasks import (
    CharacterRetriever, SpanAligner, StructuredRetriever, EventLexicon,
    align_causal, align_tree, valid_tree, set_f1, RelationLexicon,
)


def test_alignment_repeated_mentions_and_replacement():
    a=SpanAligner('头痛导致发热，头痛持续。','头痛导致咳嗽，头痛持续。')
    assert a.locate('头痛',7)==(7,9,'头痛')
    assert a.locate('发热',4)==(4,6,'咳嗽')
    assert a.locate('不存在') is None


def test_causal_nested_boundaries_come_from_new_text():
    old='头痛导致发热';new='头痛导致咳嗽'
    r={'head':{'mention':'头痛','start_idx':0,'end_idx':2},'relation':1,
       'tail':{'type':'mention','mention':'发热','start_idx':4,'end_idx':6}}
    pred=align_causal(r,SpanAligner(old,new))
    for mention in (pred['head'],pred['tail']):
        assert new[mention['start_idx']:mention['end_idx']]==mention['mention']
    assert pred['tail']['mention']=='咳嗽'


def test_tree_validation_rejects_trailing_nodes_and_missing_children():
    c={'role':'C','triples':[],'logical_rel':'null'}
    d={'role':'D','triples':[],'logical_rel':'null'}
    assert valid_tree([c,d,d])
    assert not valid_tree([c,d])
    assert not valid_tree([d,d])
    assert not valid_tree([])


def test_tree_alignment_drops_foreign_objects_and_keeps_binary_structure():
    tree=[{'role':'C','triples':[['患者','临床表现','发热']],'logical_rel':'null'},
          {'role':'D','triples':[['患者','治疗药物','阿莫西林']],'logical_rel':'null'},
          {'role':'D','triples':[],'logical_rel':'null'}]
    pred=align_tree(tree,SpanAligner('发热用阿莫西林治疗','腹痛需要检查'))
    assert valid_tree(pred)
    assert all(not node['triples'] for node in pred)
    assert tree[0]['triples']  # Input is immutable.


def test_retrieval_vocabulary_never_fits_test_text():
    model=CharacterRetriever(['头痛发热','头痛咳嗽'])
    before=dict(model.vectorizer.vocabulary_)
    model.nearest(['未知特殊字符Q'],k=5)
    assert model.vectorizer.vocabulary_==before
    assert 'Q' not in before


def test_event_negation_and_attribute_grounding():
    rows=[{'id':'train','text':'右肺结节', 'event':[{'core_name':'结节','tendency':'',
          'character':['毛刺'],'anatomy_list':['右肺']}]}]
    pred=EventLexicon(rows).predict([{'id':'test','text':'未见右肺结节'}])[0]
    assert pred['id']=='test'
    assert pred['event']==[{'core_name':'结节','tendency':'否定','character':[],'anatomy_list':['右肺']}]


def test_relation_markers_preserve_argument_order():
    text='发热使用退烧药'
    f=RelationLexicon.feature(text,(0,2,'发热'),(4,7,'退烧药'))
    assert '【主体开始】发热【主体结束】' in f
    assert '【客体开始】退烧药【客体结束】' in f


def test_set_f1_deduplicates_predictions():
    assert set_f1([[1,1,2]],[[1,3]])['micro_f1']==.5


def test_conditional_relation_checks_both_inner_mentions():
    from cblue_project.full_submission import validate_causal
    import pytest
    text='发热导致头痛'
    relation={'head':{'mention':'发热','start_idx':0,'end_idx':2},'relation':2,
       'tail':{'type':'relation','head':{'mention':'发热','start_idx':0,'end_idx':2},'relation':1,
               'tail':{'mention':'头痛','start_idx':4,'end_idx':6}}}
    validate_causal(text,relation)
    relation['tail']['tail']['end_idx']=5
    with pytest.raises(ValueError,match='does not match'):validate_causal(text,relation)


def test_search_validator_rejects_duplicate_and_unknown_docs(tmp_path):
    from cblue_project.full_submission import validate_remaining
    import pytest
    source=tmp_path/'source.tsv';source.write_text('q1\t\n')
    pred=tmp_path/'KUAKE-IR_test.tsv';pred.write_text('q1\t'+','.join(['1']*10)+'\n')
    with pytest.raises(ValueError,match='distinct'):validate_remaining('ir',source,pred,{'1'})
    pred.write_text('q1\t'+','.join(str(i) for i in range(10))+'\n')
    with pytest.raises(ValueError,match='Unknown'):validate_remaining('ir',source,pred,{'1'})
    assert validate_remaining('ir',source,pred,set(map(str,range(10))))['count']==1


def test_dialogue_response_fit_uses_only_prior_turns():
    from cblue_project.medical_retrieval import DialogueRetriever
    dialogs=[[{'id':'Patient','Sentence':'发热'},
              {'id':'Doctor','Sentence':'多喝水'},
              {'id':'Patient','Sentence':'头痛'},
              {'id':'Doctor','Sentence':'请检查'}]]
    model=DialogueRetriever.__new__(DialogueRetriever)
    # The context construction is checked through the real constructor on a
    # repeated corpus, since min_df=2 is intentionally fixed for response retrieval.
    model=DialogueRetriever(dialogs*2)
    assert model.examples[0]['history']==['患者：发热']
    assert model.examples[0]['output']=='多喝水'
    assert all('请检查' not in '\n'.join(r['history']) for r in model.examples)


def test_causal_decoder_reconstructs_conditional_and_offsets():
    from cblue_project.causal_linker import decode,evaluate
    row={'text':'发热引起头痛伴咳嗽'}
    condition,cause,effect=(0,2),(4,6),(7,9)
    scored=[{(cause,effect,0):2.,(condition,cause,2):2.,(condition,effect,3):2.}]
    pred=decode([row],scored,0.)
    relations=pred[0]['relation_of_mention']
    assert len(relations)==1 and relations[0]['relation']==2
    assert relations[0]['tail']['head']['mention']=='头痛'
    assert relations[0]['tail']['tail']['mention']=='咳嗽'
    assert evaluate(pred,pred)['micro_f1']==1.


def test_linker_allows_reverse_links_but_rejects_reverse_entity_spans():
    import torch
    from types import SimpleNamespace
    from cblue_project.causal_linker import LinkModel
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(hidden_size=8)
        def forward(self,**kw):
            return SimpleNamespace(last_hidden_state=torch.ones((1,3,8)))
    model=LinkModel(Encoder())
    logits=model({},torch.tensor([[True,True,False]]))
    assert logits[0,0,1,0]<-1e10
    assert logits[0,2,1,0]>-1e10
    assert logits[0,2,0,2]<-1e10


def test_tree_subject_generalization_is_explicit_and_source_grounded():
    old='糖尿病患者@如果发热，建议检查。';new='胃炎患者@如果发热，建议检查。'
    assert SpanAligner(old,new).locate('糖尿病患者') is None
    assert SpanAligner(old,new,map_subject=True).locate('糖尿病患者')==(0,4,'胃炎患者')


def test_retrieval_reader_preserves_label_free_official_query_ids(tmp_path):
    from cblue_project.medical_retrieval import read_tsv
    path=tmp_path/'test.tsv';path.write_text('1\t\n2\n3\t正文\n3000    \n')
    assert read_tsv(path)==[('1',''),('2',''),('3','正文'),('3000','')]


def test_official_checker_receives_submission_basename(tmp_path):
    import subprocess,sys
    from pathlib import Path
    folder=Path(__file__).resolve().parents[1]/'data/alltasks_20261030/official_checkers'
    if not folder.exists():
        import pytest;pytest.skip('Optional downloaded official checker archive')
    source=tmp_path/'source.jsonl';source.write_text('{"text":"发热","spo_list":[]}\n')
    pred=tmp_path/'CMeIE-V2_test.jsonl';pred.write_text(source.read_text())
    result=subprocess.run([sys.executable,str(folder/'format_checker_CMeIE.py'),str(source),pred.name],
                          cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode==0 and 'Format Check Success!' in result.stdout
