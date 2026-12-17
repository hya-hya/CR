"""验证按国际服运行指纹编译普通模式卡表时的资源选择。"""
import hashlib
import json
from zipfile import ZipFile

import pytest

from native_runner.crx_engine.build_runtime_cards import extract_logic


def resources(tmp_path):
    pack = tmp_path / "pack.apk"
    update = tmp_path / "update"
    (update / "csv_logic").mkdir(parents=True)
    with ZipFile(pack, "w") as z:
        z.writestr("assets/csv_logic/a.csv", b"Name\na\n")
        z.writestr("assets/csv_logic/b.csv", b"Name\nold\n")
        z.writestr("assets/csv_logic/removed.csv", b"Name\nremoved\n")
    (update / "csv_logic/b.csv").write_bytes(b"Name\nb\n")
    rows = [{"file": f"csv_logic/{key}.csv", "sha": hashlib.sha1(f"Name\n{key}\n".encode()).hexdigest()}
            for key in "ab"]
    (update / "fingerprint.json").write_text(json.dumps(dict(version="17.456.261210", files=rows)))
    return pack, update


def test_runtime_overlay(tmp_path):
    pack, update = resources(tmp_path)
    out = tmp_path / "out"
    info = extract_logic(pack, update, out)
    assert info["files"] == 2 and info["updated"] == 1
    assert (out / "csv_logic/a.csv").read_bytes() == b"Name\na\n"
    assert (out / "csv_logic/b.csv").read_bytes() == b"Name\nb\n"
    assert not (out / "csv_logic/removed.csv").exists()


def test_bad_patch_cannot_use_pack(tmp_path):
    pack, update = resources(tmp_path)
    (update / "csv_logic/a.csv").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="不一致"):
        extract_logic(pack, update, tmp_path / "out")


@pytest.mark.parametrize("path", ["csv_logic/a.csv", "csv_logic/../other", "csv_logic//a.csv"])
def test_bad_resource_path(tmp_path, path):
    pack, update = resources(tmp_path)
    index = update / "fingerprint.json"
    meta = json.loads(index.read_text())
    meta["files"][1]["file"] = path
    index.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="路径"):
        extract_logic(pack, update, tmp_path / "out")


def test_shipped_logic_uses_embedded_index(tmp_path):
    pack, update = resources(tmp_path)
    index = json.loads((update / "fingerprint.json").read_bytes())
    index["files"][1]["sha"] = hashlib.sha1(b"Name\nold\n").hexdigest()
    with ZipFile(pack, "a") as archive:
        archive.writestr("assets/fingerprint.json", json.dumps(index))
    out = tmp_path / "shipped"
    info = extract_logic(pack, None, out)
    assert info["updated"] == 0
    assert (out / "csv_logic/b.csv").read_bytes() == b"Name\nold\n"


@pytest.mark.parametrize("args", [("runtime", None), (None, "update")])
def test_runtime_pair_required(tmp_path, args):
    from native_runner.crx_engine.build_runtime_cards import build

    runtime, update = args
    with pytest.raises(ValueError, match="成对提供"):
        build(tmp_path / "missing.apk", update, runtime, tmp_path / "out")
    assert not (tmp_path / "out").exists()
