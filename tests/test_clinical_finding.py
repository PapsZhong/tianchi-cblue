import copy
import pytest
from cblue_project.clinical_finding import (finding_rows,fill_predictions,write_jsonl,
                                           validate_finding,FILENAME)


def dialogs():
    return [{"dialog_id":1,"dialog_info":[
        {"sentence_id":1,"text":"咳嗽吗","sender":"医生","ner":[
            {"mention":"咳嗽吗","name":"咳嗽","range":[0,5],"attr":"其他"},
            {"mention":"咳嗽吗","name":"咳嗽","range":[0,5],"attr":"阳性"},
            {"mention":"","name":"","range":[2,2],"attr":"不标注"}]},
        {"sentence_id":2,"text":"没有","sender":"患者","ner":[]}]}]


def test_features_use_text_neighbors_and_never_any_attr():
    raw=dialogs();rows=finding_rows(raw,False)
    assert len(rows)==3 and rows[0]["id"]!=rows[1]["id"]
    assert rows[0]["official_key"]==rows[1]["official_key"]
    assert "患者：没有" in rows[0]["context"]
    assert "【目标】咳嗽吗【结束】" in rows[0]["near"]
    assert rows[0]["provided_end_beyond_text"] is True
    modified=copy.deepcopy(raw)
    for sentence in modified[0]["dialog_info"]:
        for entity in sentence["ner"]:entity["attr"]="DO_NOT_LEAK"
    assert finding_rows(modified,False)==rows
    assert finding_rows(raw)[0]["label"]=="其他"


def test_export_preserves_duplicate_and_empty_mentions_and_all_other_fields(tmp_path):
    raw=dialogs();source=tmp_path/"source.jsonl";pred=tmp_path/FILENAME
    write_jsonl(source,raw);result=fill_predictions(raw,["阴性","阴性","不标注"])
    write_jsonl(pred,result)
    assert validate_finding(source,pred)["count"]==3
    assert raw[0]["dialog_info"][0]["ner"][0]["attr"]=="其他"
    result[0]["dialog_info"][0]["sender"]="患者"
    write_jsonl(pred,result)
    with pytest.raises(ValueError,match="other than attr"):
        validate_finding(source,pred)
    with pytest.raises(ValueError,match="Prediction count"):
        fill_predictions(raw,["阴性"]*4)
