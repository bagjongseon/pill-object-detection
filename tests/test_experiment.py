"""실행 경로 보호 및 파일 지문 검사."""

import json
from pathlib import Path

import pytest
import yaml

from pill_detection.experiment import create_run, environment, sha256
from pill_detection.pipeline import run_demo

DEFAULT = Path(__file__).parents[1] / "configs/default.yaml"


def test_isolated_runs(tmp_path):
    first = create_run(tmp_path, "demo-1")
    marker = first / "keep"
    marker.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        create_run(tmp_path, "demo-1")
    assert marker.read_bytes() == b"old"
    assert create_run(tmp_path) != create_run(tmp_path)


@pytest.mark.parametrize("key", ["", "..", "../escape", "a/b", r"a\b", "C:drive", "CON"])
def test_invalid_run_id(tmp_path, key):
    with pytest.raises(ValueError, match="run_id"):
        create_run(tmp_path, key)
    assert not list(tmp_path.iterdir())


def test_hash_identity_and_change(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"abc")
    b.write_bytes(a.read_bytes())
    assert sha256(a) == sha256(b) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    b.write_bytes(b"def")
    assert sha256(a) != sha256(b)


def test_environment(monkeypatch):
    from importlib import metadata

    def version(name):
        if name == "torch":
            raise metadata.PackageNotFoundError(name)
        return "test"

    monkeypatch.setattr(metadata, "version", version)
    info = environment()
    assert info["python"] and info["os"]
    assert info["packages"]["torch"] == {"installed": False, "version": None}
    assert info["packages"]["PyYAML"] == {"installed": True, "version": "test"}


def test_custom_checkpoint_and_settings(tmp_path):
    config = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    config["model"] = dict(family="rtdetr", size="l", checkpoint="dummy.pt")
    config["train"].update(seed=17, batch_size=2)
    config["inference"]["confidence"] = 0.8
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        run_demo(path, tmp_path, run_id="missing")
    assert not (tmp_path / "missing").exists()
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"synthetic placeholder")
    folder = run_demo(path, tmp_path)
    info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert info["checkpoint_sha256"] == sha256(checkpoint)
    assert info["requested"]["family"] == "rtdetr"
    assert info["calls"] == [{"constructor": "DemoModel", "argument_name": "dummy.pt"}]
    assert info["mock"] and not info["weights_loaded"] and info["match_status"] == "unverified"
    applied = json.loads((folder / "applied_config.json").read_text(encoding="utf-8"))
    assert applied["split"]["seed"] == 17 and applied["evaluation"]["batch"] == 2
    assert applied["inference"]["confidence"] == 0.8
    assert "epochs" not in str(applied)
    for artifact in folder.rglob("*.json"):
        assert tmp_path.name not in artifact.read_text(encoding="utf-8")
