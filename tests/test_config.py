from pathlib import Path

import pytest
import yaml

from pill_detection.config import Config, InferenceConfig, ModelConfig, TrainConfig, load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.yaml"


def test_defaults():
    assert load_config(DEFAULT) == Config(
        ModelConfig("yolo11", "m"), 1280,
        TrainConfig(16, 80, 0.0003, 0.0001, "AdamW", 42, 1.0, 15.0),
        InferenceConfig(0.25, 4, False),
    )


@pytest.fixture
def settings():
    return yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))


def read(tmp_path, settings):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return load_config(path)


@pytest.mark.parametrize("key", ["model", "image_size", "train", "inference"])
def test_missing_section(settings, tmp_path, key):
    del settings[key]
    with pytest.raises(ValueError, match=key):
        read(tmp_path, settings)


def test_missing_field(settings, tmp_path):
    del settings["train"]["epochs"]
    with pytest.raises(ValueError, match="train.epochs"):
        read(tmp_path, settings)


@pytest.mark.parametrize(("section", "key", "value"), [
    (None, "image_size", 0), (None, "image_size", 640.5),
    (None, "train", []), ("train", "typo", 2),
    ("train", "epochs", -1), ("train", "epochs", "80"),
    ("train", "batch_size", True), ("train", "batch_size", 0),
    ("train", "learning_rate", 0), ("train", "learning_rate", -1),
    ("train", "learning_rate", 1.1), ("train", "learning_rate", float("nan")),
    ("train", "weight_decay", -0.1), ("train", "weight_decay", 1.1),
    ("train", "seed", -1), ("train", "optimizer", " "),
    ("train", "mosaic", 2), ("train", "degrees", 181),
    ("inference", "confidence", -0.1), ("inference", "confidence", 1.1),
    ("inference", "confidence", float("inf")), ("inference", "tta", "false"),
    ("inference", "max_detections", 0), ("inference", "max_detections", 1.5),
    ("model", "family", "other"), ("model", "size", "z"),
    ("model", "checkpoint", "missing.pt"), ("model", "checkpoint", "."),
    ("model", "checkpoint", 12), ("model", "checkpoint", ""),
])
def test_invalid(settings, tmp_path, section, key, value):
    target = settings if section is None else settings[section]
    target[key] = value
    with pytest.raises(ValueError, match=key):
        read(tmp_path, settings)


@pytest.mark.parametrize("confidence", [0, 1])
def test_boundaries(settings, tmp_path, confidence):
    settings["inference"]["confidence"] = confidence
    settings["train"].update(seed=0, weight_decay=0, learning_rate=1)
    del settings["model"]["checkpoint"]
    assert read(tmp_path, settings).inference.confidence == confidence


def test_relative_checkpoint(settings, tmp_path):
    file = tmp_path / "가중치.pt"
    file.touch()
    settings["model"]["checkpoint"] = file.name
    assert read(tmp_path, settings).model.checkpoint == file.resolve()


def test_reject_duplicate_yaml_setting(tmp_path):
    path = tmp_path / "dup.yaml"
    path.write_text(DEFAULT.read_text(encoding="utf-8") + "  confidence: 0.8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="중복"):
        load_config(path)


def test_direct_config_validation():
    from dataclasses import replace

    base = load_config(DEFAULT)
    with pytest.raises(ValueError, match="confidence"):
        replace(base.inference, confidence=True)
    with pytest.raises(ValueError, match="epochs"):
        replace(base.train, epochs=-1)
    with pytest.raises(ValueError, match="image_size"):
        replace(base, image_size=0)
    with pytest.raises(ValueError, match="model"):
        replace(base, model=ModelConfig("rtdetr", "m"))
