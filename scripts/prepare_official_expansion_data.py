"""Verify authenticated Tianchi archives and build a separate, immutable data view.

The legacy directory names are adapter roles, not provenance claims. No URL with
an authentication signature, raw dialogue or contact information is recorded.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

from cblue_project.data import sha256, write_json
from cblue_project.expansion_data import dialogue_rows, sentence_symptoms

LOCKED_ARCHIVES = {
    "CMeEE-V2.zip": "bbd6beb390ddd2ac79f3ca7ec15aa5ba8564ed90bff1da269c71d38ec67c600b",
    "CHIP-CDN.zip": "1c33680d7c1668b2e4ebde5c5fbbaa95aa3caadd13b3969f5fae091905430553",
    "IMCS-V2-NER.zip": "84e34d2417b839d9fbe5c5f391e44de2a9b01bd5f31d576b8feccc78c1dfbc67",
    "IMCS-V2-DAC.zip": "d9c048e664b035c794c30e0ee4ded5e7d5f6c4e119ed3fceb106ea17e1ca6d19",
    "IMCS-V2-SR.zip": "a5944e616bc0f1e668966c2fc7ccb3971c754f291e18b52f7c7efcb3d3bdc626",
    "IMCS-V2-MRG.zip": "e643cef424699650a2c1dbc0a97393511edbfde4f272a1a2c1df3929c20b4449",
    "format_checker_20230510.zip": "a526b8614bbc429d04942571ebbc8872c5f4fa72d0a27f83f4dd0e06c79f6275",
}


def member(archive, basename):
    matches = [m for m in archive.infolist() if Path(m.filename).name == basename and not m.is_dir()]
    if len(matches) != 1 or matches[0].file_size > 128 * 1024**2:
        raise ValueError("Missing, duplicate or oversized member: " + basename)
    return archive.read(matches[0])


def retain(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Refusing to replace different data: " + str(path))
        return
    path.write_bytes(payload)


def prepare(archives, mirror, output):
    archives, mirror, output = map(Path, (archives, mirror, output))
    for name, expected in LOCKED_ARCHIVES.items():
        if sha256(archives/name) != expected:
            raise ValueError("Official archive fingerprint mismatch: " + name)
    report = {"source": "authenticated Tianchi dataset 95414", "archive_sha256": LOCKED_ARCHIVES,
              "official_cmeee_end": "exclusive", "imcs": {}, "cmeee": {}, "cdn": {}}
    for split in ("train", "dev", "test"):
        name = f"IMCS-V2_{split}.json"
        payloads = []
        for task in ("NER", "DAC", "SR", "MRG"):
            with zipfile.ZipFile(archives/f"IMCS-V2-{task}.zip") as z:
                payloads.append(member(z, name))
        if any(p != payloads[0] for p in payloads):
            raise ValueError("IMCS tasks have different shared splits")
        retain(output/"mirror_imcs"/name, payloads[0])
        official = json.loads(payloads[0]); old = json.loads((mirror/"mirror_imcs"/name).read_bytes())
        if list(official) != list(old):
            raise ValueError("IMCS dialogue IDs/order changed")
        # DAC and MRG inputs and targets must be identical to reuse their models.
        if dialogue_rows(official, split != "test") != dialogue_rows(old, split != "test"):
            raise ValueError("DAC input or gold changed; retraining required")
        for did, dialog in official.items():
            for key in ("diagnosis", "self_report", "report"):
                if dialog.get(key) != old[did].get(key):
                    raise ValueError("MRG input or gold changed; retraining required")
        new_sent = [s for d in official.values() for s in d["dialogue"]]
        old_sent = [s for d in old.values() for s in d["dialogue"]]
        audit = {"dialogues": len(official), "sentences": len(new_sent),
                 "all_four_archives_byte_identical": True, "dac_inputs_and_gold_identical": True,
                 "mrg_inputs_and_gold_identical": True,
                 "ner_annotation_changed_sentences": sum(a.get("BIO_label") != b.get("BIO_label")
                                                        for a,b in zip(new_sent, old_sent))}
        if split != "test":
            if any(sentence_symptoms(s) != s["local_implicit_info"] for s in new_sent):
                raise ValueError("Symptom adapter differs from official local gold")
            audit["sr_local_gold_changed_sentences"] = sum(sentence_symptoms(a) != sentence_symptoms(b)
                                                           for a,b in zip(new_sent, old_sent))
            audit["sr_global_gold_changed_dialogues"] = sum(
                d["implicit_info"] != old[did]["implicit_info"] for did,d in official.items())
        report["imcs"][split] = audit
        name = f"CMeEE-V2_{split}.json"
        with zipfile.ZipFile(archives/"CMeEE-V2.zip") as z:
            payload = member(z, name)
        retain(output/"mirror_cmeee"/name, payload)
        current = json.loads(payload)
        reference = mirror/("mirror_cmeee" if split == "test" else "converted_cmeee")/name
        if current != json.loads(reference.read_bytes()):
            raise ValueError("CMeEE annotations differ after offset conversion")
        if split != "test":
            for row in current:
                for e in row["entities"]:
                    if row["text"][e["start_idx"]:e["end_idx"]] != e["entity"]:
                        raise ValueError("Official CMeEE is not consistently exclusive")
            retain(output/"converted_cmeee"/name, payload)
        report["cmeee"][split] = {"records": len(current), "training_view_semantically_identical": True}
        name = f"CHIP-CDN_{split}.json"
        with zipfile.ZipFile(archives/"CHIP-CDN.zip") as z:
            payload = member(z, name)
        retain(output/"raw/CHIP-CDN"/name, payload)
        current = json.loads(payload); old = json.loads((mirror/"raw/CHIP-CDN"/name).read_bytes())
        if [x["text"] for x in current] != [x["text"] for x in old]:
            raise ValueError("CDN text/order differs")
        if split != "test" and current != old:
            raise ValueError("CDN gold differs")
        if split == "test" and any(x.get("normalized_result", "") for x in current):
            raise ValueError("Unexpected labeled test data")
        report["cdn"][split] = {"text_order_identical": True, "gold_identical": split != "test",
                                "difference": "empty target field only" if split == "test" else None}
    with zipfile.ZipFile(archives/"IMCS-V2-SR.zip") as z:
        payload = member(z, "mappings.json"); mappings = json.loads(payload)
    retain(output/"mirror_imcs/mappings.json", payload)
    norms = [n for n,i in sorted(mappings[0].items(), key=lambda x:x[1])]
    if len(norms) != 444 or set(mappings[0].values()) != set(range(444)):
        raise ValueError("Unexpected symptom dictionary")
    stream = io.StringIO(newline=""); writer = csv.writer(stream); writer.writerow(["norm"])
    writer.writerows([[n] for n in norms])
    retain(output/"mirror_imcs/symptom_norm.csv", stream.getvalue().encode("utf-8"))
    report["official_symptom_vocabulary_size"] = len(norms)
    with zipfile.ZipFile(archives/"CHIP-CDN.zip") as z:
        names = [Path(m.filename).name for m in z.infolist() if m.filename.endswith(".xlsx")]
        if len(names) != 1: raise ValueError("Missing/duplicate ICD dictionary")
        retain(output/"raw/CHIP-CDN"/names[0], member(z,names[0]))
    with zipfile.ZipFile(archives/"format_checker_20230510.zip") as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if not info.is_dir() and name.endswith(".py"):
                retain(output/"official_checkers"/name, member(z,name))
    manifest = {"data_origin": "authenticated_tianchi_95414_20261030", "files": {},
                "tianchi_reference": "https://tianchi.aliyun.com/dataset/95414",
                "archives": LOCKED_ARCHIVES, "role_directory_names_are_legacy_adapter_names": True}
    for path in sorted(output.rglob("*")):
        if (path.is_file() and path.name != "source_manifest.json" and
                "__pycache__" not in path.parts and path.suffix != ".pyc"):
            manifest["files"][str(path.relative_to(output))] = {"sha256": sha256(path)}
    retain(output/"source_manifest.json",(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    report["official_source_manifest_sha256"] = sha256(output/"source_manifest.json")
    report["mirror_source_manifest_sha256"] = sha256(mirror/"source_manifest.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archives", "mirror", "output", "report"): p.add_argument("--"+name, required=True)
    args = p.parse_args(); result = prepare(args.archives,args.mirror,args.output)
    write_json(args.report,result); print(json.dumps(result,ensure_ascii=False))
