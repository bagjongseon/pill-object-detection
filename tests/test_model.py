import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pill_detection.config import ModelConfig
from pill_detection.model import create_model, resolve_weights


@pytest.mark.parametrize(("family", "size", "name"), [
    ("yolo11", "n", "yolo11n.pt"),
    ("yolo11", "s", "yolo11s.pt"),
    ("yolo11", "m", "yolo11m.pt"),
    ("yolo11", "l", "yolo11l.pt"),
    ("yolo11", "x", "yolo11x.pt"),
    ("rtdetr", "l", "rtdetr-l.pt"),
])
def test_dispatch(family, size, name, monkeypatch):
    yolo, rt = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=yolo, RTDETR=rt))
    config = ModelConfig(family, size)
    assert resolve_weights(config) == name
    selected, other = (yolo, rt) if family == "yolo11" else (rt, yolo)
    assert create_model(config) is selected.return_value
    selected.assert_called_once_with(name)
    other.assert_not_called()


@pytest.mark.parametrize(("family", "size"), [
    ("unknown", "m"), ("rtdetr", "x"), ("yolo11", ""), ("yolo11", 1),
])
def test_invalid_request(family, size):
    constructor = Mock()
    with pytest.raises(ValueError, match="model"):
        create_model(ModelConfig(family, size), constructors={family: constructor})
    constructor.assert_not_called()


def test_local_checkpoint_rechecked(tmp_path):
    checkpoint = tmp_path / "local.pt"
    checkpoint.touch()
    config = ModelConfig("rtdetr", "l", checkpoint)
    constructor = Mock()
    create_model(config, constructors={"rtdetr": constructor})
    constructor.assert_called_once_with(str(checkpoint.resolve()))
    checkpoint.unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        create_model(config, constructors={"rtdetr": constructor})
    assert constructor.call_count == 1


def test_clean_import_and_validation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {"torch", "ultralytics"}:
        raise RuntimeError(args[0])
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(event)
sys.addaudithook(guard)
from pill_detection.config import load_config
from pill_detection.model import resolve_weights
assert resolve_weights(load_config(sys.argv[2]).model) == "yolo11m.pt"
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(root / "src"),
         str(root / "configs/default.yaml")],
        cwd=tmp_path, check=True,
    )
    assert not list(tmp_path.iterdir())
