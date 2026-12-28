import pytest
from cblue_project.expansion_data import bio_spans, dialogue_rows, sentence_symptoms


def test_bio_exclusive_boundaries_and_orphan_i():
    assert bio_spans("高热咳嗽", "B-Symptom I-Symptom B-Symptom I-Symptom") == [
        (0, 2, "Symptom"), (2, 4, "Symptom")]
    assert bio_spans("ab", ["I-Drug", "I-Drug"]) == [(0, 2, "Drug")]
    with pytest.raises(ValueError, match="length mismatch"):
        bio_spans("高热", "O")


def test_text_only_context_and_duplicate_ids():
    dialog = {"x": {"self_report": "自诉", "dialogue": [
        {"sentence_id": "1", "speaker": "医生", "sentence": "发热吗", "dialogue_act": "SECRET"},
        {"sentence_id": "2", "speaker": "患者", "sentence": "没有", "dialogue_act": "GOLD"}]}}
    rows = dialogue_rows(dialog)
    assert rows[1]["context"] == "自诉\n医生：发热吗"
    assert "SECRET" not in rows[1]["context"]
    assert dialogue_rows(dialog, False)[1].get("label") is None
    dialog["x"]["dialogue"][1]["sentence_id"] = "1"
    with pytest.raises(ValueError, match="Duplicate"):
        dialogue_rows(dialog)


def test_official_symptom_priority():
    assert sentence_symptoms({"symptom_norm": ["咳嗽"] * 3,
                              "symptom_type": ["2", "1", "0"]}) == {"咳嗽": "1"}


def test_nested_spans_windows_and_global_pointer_gradients():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel
    from cblue_project.span_model import SpanModel, make_windows, multilabel_loss, span_metrics, flat_spans
    torch.set_num_threads(1)
    rows = [{"text": "甲"*300, "entities": [(190, 210, "sym"), (195, 200, "bod")]}]
    windows = make_windows(rows, 256)
    assert any((a+w["offset"], b+w["offset"], k) == (190, 210, "sym")
               for w in windows for a,b,k in w["entities"])
    scored = [{(190,210,"sym"): 3., (195,200,"bod"): 2.}]
    assert span_metrics(rows, scored)["micro_f1"] == 1
    assert len(flat_spans(scored[0])) == 1
    encoder = BertModel(BertConfig(vocab_size=20, hidden_size=16, num_hidden_layers=1,
                                  num_attention_heads=2, intermediate_size=24))
    model = SpanModel(encoder, 2, head_size=8)
    inputs = {"input_ids": torch.tensor([[1,2,3,4,0]]), "attention_mask": torch.tensor([[1,1,1,1,0]])}
    valid = torch.tensor([[False,True,True,False,False]])
    scores = model(inputs, valid)
    assert scores[0,0,1,1] > -1e10
    assert scores[0,0,2,1] < -1e10
    assert scores[0,0,1,3] < -1e10
    gold = torch.zeros_like(scores); gold[0,0,1,2] = 1
    loss = multilabel_loss(scores, gold)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.projection.weight.grad).all()


def test_joint_symptom_decode_and_dialogue_aggregation():
    pytest.importorskip("torch")
    import numpy as np
    from cblue_project.symptom_model import symptom_predictions, merge_symptoms, map_f1
    rows = [{"dialog_id":"x"}, {"dialog_id":"x"}]
    # The state index is the official integer state: 0 negative, 1 positive, 2 uncertain.
    logits = np.array([[3., -2., -3.], [-3., 2., -4.]])
    pred = symptom_predictions(logits, ["咳嗽"], 0.)
    assert pred == [{"咳嗽":"0"}, {"咳嗽":"1"}]
    assert merge_symptoms(rows,pred,logits,["咳嗽"],"priority") == {"x":{"咳嗽":"1"}}
    assert merge_symptoms(rows,pred,logits,["咳嗽"],"confidence") == {"x":{"咳嗽":"0"}}
    assert map_f1(pred,pred)["micro_f1"] == 1.
    assert symptom_predictions(np.full((1,3), -1.), ["咳嗽"], 0.) == [{}]
    assert symptom_predictions([[1.,1.,-2.,0.,-1.,-2.]], ["咳嗽","发热"],0.)==[{"咳嗽":"0"}]


def test_span_batch_masks_special_tokens_and_padding():
    torch=pytest.importorskip("torch")
    from cblue_project.span_model import collate
    class Pad:
        def pad(self,features,return_tensors):
            return {key:torch.tensor([f[key]+[0]*(5-len(f[key])) for f in features])
                    for key in features[0]}
    encoded={"input_ids":[[1,2,3,4],[1,5,6,7,4]],
             "attention_mask":[[1]*4,[1]*5],
             "offset_mapping":[[(0,0),(0,1),(1,2),(0,0)],
                               [(0,0),(0,1),(1,2),(2,3),(0,0)]]}
    windows=[{"entities":[(0,2,"sym")]},{"entities":[(1,3,"sym")]}]
    inputs,valid,gold=collate(Pad(),encoded,windows,[0,1],["sym"],"cpu",True)
    assert valid.tolist()==[[False,True,True,False,False],[False,True,True,True,False]]
    assert gold.nonzero().tolist()==[[0,0,1,2],[1,0,2,3]]
    assert inputs["attention_mask"][0,-1].item()==0
    assert collate(Pad(),encoded,windows,[0,1],["sym"],"cpu",False)[2] is None


def test_normalization_retriever_multilabel_metrics_and_no_dev_fit():
    from cblue_project.normalization import NormalizationRetriever, decode_terms, term_metrics
    model=NormalizationRetriever(["糖尿病","高血压"],[{"text":"血糖病", "normalized_result":"糖尿病"}])
    result=model.retrieve(["糖尿病"],top_k=2,alias_weight=0.)[0]
    assert result[0][0]=="糖尿病"
    assert decode_terms(result,1.1)==["糖尿病"]
    assert "验证专用" not in model.vectorizer.vocabulary_
    rows=[{"normalized_result":"糖尿病##高血压"}]
    assert term_metrics(rows,[["糖尿病"]])["micro_f1"]==pytest.approx(2/3)


def test_report_retrieval_uses_only_text_and_train_reports():
    pytest.importorskip("rouge")
    from cblue_project.report_retrieval import ReportRetriever, FIELDS, score_report
    report={k:"糖尿病" for k in FIELDS}
    dialogs={"x":{"self_report":"糖尿病糖尿病","dialogue":[],"report":[report]}}
    model=ReportRetriever({**dialogs,"y":dialogs["x"]})
    pred=model.predict({"dev":{"self_report":"糖尿病","dialogue":[]}})
    assert pred["dev"]==report
    assert min(score_report((report,[report,report])))>.999


def test_expanded_submission_ids_boundaries_and_baseline_preservation(tmp_path):
    import zipfile
    from cblue_project.data import write_json,sha256
    from cblue_project.expanded_submission import validate_expansion,package_expansion,EXPANDED_TASKS
    data=tmp_path/"data";pred=tmp_path/"pred";pred.mkdir()
    write_json(data/"mirror_imcs/IMCS-V2_test.json",{"x":{"dialogue":[
        {"sentence_id":"1","sentence":"咳嗽","speaker":"患者"}]}})
    (data/"mirror_imcs/symptom_norm.csv").write_text("norm\n咳嗽\n")
    write_json(data/"mirror_cmeee/CMeEE-V2_test.json",[{"text":"咳嗽","entities":[]}])
    write_json(data/"raw/CHIP-CDN/CHIP-CDN_test.json",[{"text":"糖尿病"}])
    values={"dac":{"x":{"1":"Inform-Symptom"}},"imcs_ner":{"x":{"1":"B-Symptom I-Symptom"}},
            "sr":{"x":{"1":{"咳嗽":"1"},"global":{"咳嗽":"1"}}},
            "mrg":{"x":{k:"无" for k in ("主诉","现病史","辅助检查","既往史","诊断","建议")}},
            "cmeee":[{"text":"咳嗽","entities":[{"start_idx":0,"end_idx":1,"type":"sym","entity":"咳嗽"}]}],
            "cdn":[{"text":"糖尿病","normalized_result":"糖尿病"}]}
    checks=[]
    for task,(filename,_) in EXPANDED_TASKS.items():
        write_json(pred/filename,values[task])
        checks.append({**validate_expansion(task,pred/filename,data),"official_checker_passed":True})
    assert next(r for r in checks if r["task"]=="sr")["task_ids"]==[105,106]
    # Current Tianchi CMeEE requires [start,end), even though the old mirror
    # uses inclusive ends. Checking only types would silently accept this error.
    with pytest.raises(ValueError,match="Entity text mismatch"):
        validate_expansion("cmeee",pred/"CMeEE-V2_test.json",data,"exclusive")
    values["cmeee"][0]["entities"][0]["end_idx"]=2
    write_json(pred/"CMeEE-V2_test.json",values["cmeee"])
    assert validate_expansion("cmeee",pred/"CMeEE-V2_test.json",data,"exclusive")["cmeee_end"]=="exclusive"
    values["cmeee"][0]["entities"][0]["end_idx"]=1
    write_json(pred/"CMeEE-V2_test.json",values["cmeee"])
    baseline=tmp_path/"baseline.zip"
    with zipfile.ZipFile(baseline,"w") as z:
        for name in ["KUAKE-QIC","KUAKE-QTR","KUAKE-QQR","CHIP-STS","CHIP-CTC"]:
            z.writestr(name+"_test.json",b"immutable evaluated bytes")
    result=tmp_path/"out.zip";manifest=tmp_path/"manifest.json"
    package_expansion(baseline,pred,{"checks":checks},result,manifest,0,sha256(baseline))
    first=sha256(result)
    with zipfile.ZipFile(result) as z:
        assert len(z.namelist())==11
        assert z.read("KUAKE-QIC_test.json")==b"immutable evaluated bytes"
    package_expansion(baseline,pred,{"checks":checks},result,manifest,0,sha256(baseline))
    assert sha256(result)==first
    write_json(pred/"IMCS-V2-SR_test.json",{"x":{"1":{"咳嗽":"1"}}})
    with pytest.raises(ValueError,match="Sentence IDs"):
        validate_expansion("sr",pred/"IMCS-V2-SR_test.json",data)
    with pytest.raises(ValueError,match="changed after validation"):
        package_expansion(baseline,pred,{"checks":checks},result,manifest,0,sha256(baseline))


def test_symptom_validation_accepts_training_label_outside_official_dictionary(tmp_path):
    from cblue_project.data import write_json
    from cblue_project.expanded_submission import validate_expansion
    data=tmp_path/"data";pred=tmp_path/"IMCS-V2-SR_test.json"
    write_json(data/"mirror_imcs/IMCS-V2_test.json",{"d":{"dialogue":[
        {"sentence_id":"1","sentence":"疼","speaker":"患者"}]}})
    (data/"mirror_imcs/symptom_norm.csv").write_text("norm\n咳嗽\n")
    write_json(data/"mirror_imcs/IMCS-V2_train.json",{"train":{"dialogue":[
        {"symptom_norm":["负压增高"]}]}})
    write_json(pred,{"d":{"1":{"负压增高":"1"},"global":{"负压增高":"1"}}})
    validate_expansion("sr",pred,data)
    write_json(pred,{"d":{"1":{"测试集臆造类别":"1"},"global":{}}})
    with pytest.raises(ValueError,match="Invalid normalized symptom"):
        validate_expansion("sr",pred,data)


def test_official_data_fingerprint_failure_does_not_write_output(tmp_path):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location("official_prepare",Path(__file__).parents[1]/"scripts/prepare_official_expansion_data.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    archives=tmp_path/"archives";archives.mkdir()
    (archives/"CMeEE-V2.zip").write_bytes(b"wrong-version archive")
    output=tmp_path/"output"
    with pytest.raises(ValueError,match="fingerprint mismatch"):
        module.prepare(archives,tmp_path/"mirror",output)
    assert not output.exists()


def test_model_restore_integrity_no_overwrite_and_path_safety(tmp_path):
    import importlib.util
    from pathlib import Path
    import zipfile
    from cblue_project.data import sha256,write_json
    spec=importlib.util.spec_from_file_location("restore_top10",Path(__file__).parents[1]/"scripts/restore_top10_models.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parts=tmp_path/"parts";parts.mkdir();archive=tmp_path/"a.zip"
    name="cblue_project/artifacts/top10_20261029/test/checkpoint/config.json"
    content=b'{"test":true}'
    info=zipfile.ZipInfo(name);info.external_attr=0o100644<<16
    with zipfile.ZipFile(archive,"w") as z:z.writestr(info,content)
    part=parts/"part-001";part.write_bytes(archive.read_bytes())
    import hashlib
    manifest={"kind":"top10_iteration_model_delta","archive_sha256":sha256(archive),
              "archive_bytes":archive.stat().st_size,
              "parts":[{"filename":part.name,"bytes":part.stat().st_size,"sha256":sha256(part)}],
              "files":[{"path":name,"bytes":len(content),"sha256":hashlib.sha256(content).hexdigest()}]}
    write_json(parts/"top10-models-manifest.json",manifest)
    project=tmp_path/"restored";result=module.restore(parts,project)
    assert result["files_restored"]==1
    target=project/"artifacts/top10_20261029/test/checkpoint/config.json"
    assert target.read_bytes()==content
    assert module.restore(parts,project)["identical_files_retained"]==1
    target.write_bytes(b"different")
    with pytest.raises(ValueError,match="Refusing to overwrite"):
        module.restore(parts,project)
    part.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="Part fingerprint mismatch"):
        module.restore(parts,tmp_path/"bad")
    manifest["files"][0]["path"]="cblue_project/artifacts/top10_20261029/../../../escaped"
    write_json(parts/"top10-models-manifest.json",manifest)
    with pytest.raises(ValueError,match="Unsafe model path"):
        module.restore(parts,tmp_path/"unsafe")
