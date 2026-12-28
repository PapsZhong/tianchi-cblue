import hashlib
import io
import zipfile

import pytest

from cblue_project.data import audit_dataset, split_path
from cblue_project.demo import make_demo
from cblue_project.download import download_data


def test_download_verifies_archive_and_each_split(monkeypatch, tmp_path):
    demo = tmp_path / "demo"
    make_demo(demo)
    buffer = io.BytesIO()
    digests = []
    with zipfile.ZipFile(buffer, "w") as handle:
        for split in ("train", "dev", "test"):
            path = split_path(demo, "qic", split)
            payload = path.read_bytes()
            digests.append(hashlib.md5(payload).hexdigest())
            handle.writestr(f"KUAKE-QIC/{path.name}", payload)
    payload = buffer.getvalue()
    from cblue_project import download
    monkeypatch.setitem(download.CHECKSUMS, "qic", (hashlib.md5(payload).hexdigest(), digests))
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    output = tmp_path / "downloaded"
    manifest = download_data(output, ["qic"])
    assert manifest["data_origin"] == "paddlenlp_mirror_checksum_verified"
    assert audit_dataset(output, "qic")["manifest_hashes_match"]
    monkeypatch.setitem(download.CHECKSUMS, "qic", ("0" * 32, digests))
    with pytest.raises(ValueError, match="校验值不一致"):
        download_data(tmp_path / "rejected", ["qic"])
    assert not (tmp_path / "rejected").exists()
