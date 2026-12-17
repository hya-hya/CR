"""出厂卡表和训练词表的静态兼容性。"""
import hashlib
import json
from types import SimpleNamespace

import pytest

from native_runner.crx_engine import ppo_card_compat as compat
from native_runner.training.replay252k.model import Policy


@pytest.fixture
def cards(tmp_path, monkeypatch):
    names = ["<技能>", *compat.hog26.DECK, *[f"牌{i}" for i in range(114)]]
    mapping = {name: 26000000 + i for i, name in enumerate(names[1:])}
    monkeypatch.setattr(compat, "resolve_native_card", lambda n: SimpleNamespace(card_id=mapping[n]))
    reference = tmp_path / "reference"
    reference.mkdir()
    spec = {str(cid): dict(name=name, cost=2, kind="troop") for name, cid in mapping.items()}
    (reference / "intl_cards.json").write_text(json.dumps(spec))
    spec["26000199"] = dict(name="新增", cost=1, kind="troop")
    data = dict(intl_cards=spec, model_catalogs=dict(card_spec_hashes=dict.fromkeys(spec, "")),
                card_costs={cid: row["cost"] for cid, row in spec.items()})

    def write():
        files = {}
        for key, obj in data.items():
            raw = json.dumps(obj).encode()
            (tmp_path / (key + ".json")).write_bytes(raw)
            files[key] = dict(sha256=hashlib.sha256(raw).hexdigest())
        (tmp_path / "manifest.json").write_text(json.dumps(dict(files=files)))
        return names, tmp_path, reference

    return data, write


def test_policy_uses_checkpoint_indices(cards):
    _, write = cards
    vocab = compat.card_mapping(*write())
    assert len(vocab) == 122 and 26000199 not in vocab
    assert vocab[26000000] == 2 and vocab[26000121] == 123
    report = compat.check_policy(Policy(placement_memory=True), compat.rl.Heads(), vocab)
    assert report["hands"] == 70 and report["conditional_grids"] == 280


@pytest.mark.parametrize("field", ["name", "cost", "kind"])
def test_changed_card_rejected(cards, field):
    data, write = cards
    data["intl_cards"]["26000000"][field] = None
    with pytest.raises(ValueError, match="语义变更"):
        compat.card_mapping(*write())


def test_scope_and_digest_required(cards):
    data, write = cards
    del data["model_catalogs"]["card_spec_hashes"]["26000000"]
    args = write()
    with pytest.raises(ValueError, match="缺失"):
        compat.card_mapping(*args)
    (args[1] / "intl_cards.json").write_text("{}")
    with pytest.raises(ValueError, match="摘要异常"):
        compat.card_mapping(*args)
