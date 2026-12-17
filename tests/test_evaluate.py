"""모든 수치와 평가 결과는 매핑 검증용 가상 데이터이며 실제 모델 성능이 아니다."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pill_detection.evaluate import (
    EvaluationMetrics, evaluate_model, extract_metrics, format_metrics, save_metrics,
)


@pytest.fixture
def fake():
    return SimpleNamespace(box=SimpleNamespace(
        mp=0, mr=1, map50=0.9123456789, map75=0.63, map=0.487654321,
    ))


def test_mapping_and_boundaries(fake):
    assert extract_metrics(fake) == EvaluationMetrics(0, 1, 0.9123456789, 0.63, 0.487654321)


def test_numpy_scalar(fake, tmp_path):
    import numpy as np
    fake.box.mp = np.float32(0.33)
    path = tmp_path / "metrics.json"
    save_metrics(extract_metrics(fake), path)
    assert json.loads(path.read_text())["precision"] == float(fake.box.mp)


def test_missing_box():
    with pytest.raises(ValueError, match="box"):
        extract_metrics(SimpleNamespace())


@pytest.mark.parametrize("attr", ["mp", "mr", "map50", "map75", "map"])
def test_missing_metric(fake, attr):
    delattr(fake.box, attr)
    with pytest.raises(ValueError, match=rf"box\.{attr} "):
        extract_metrics(fake)


@pytest.mark.parametrize(("bad", "error"), [
    (-0.1, ValueError), (1.01, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), ("0.2", TypeError), (True, TypeError),
])
def test_invalid_metric(fake, bad, error):
    fake.box.map = bad
    with pytest.raises(error, match="map50_95"):
        extract_metrics(fake)


@pytest.fixture
def options(tmp_path):
    path = tmp_path / "data.yaml"
    path.touch()
    return dict(model_ref="테스트용 가상 모델", data_yaml=path, image_size=512, batch_size=3)


def test_validation_call_and_result(fake, options):
    model = Mock()
    model.val.return_value = fake
    result = evaluate_model(model, **options)
    model.val.assert_called_once_with(
        data=str(options["data_yaml"].resolve()), split="val", imgsz=512, batch=3,
    )
    model.predict.assert_not_called()
    assert result.metrics == extract_metrics(fake)
    assert result.model_ref == options["model_ref"]
    assert (result.data, result.split, result.imgsz, result.batch) == (
        str(options["data_yaml"].resolve()), "val", 512, 3,
    )


def test_failure_propagates(options):
    model = Mock()
    model.val.side_effect = RuntimeError("가상 평가 실패")
    with pytest.raises(RuntimeError, match="가상 평가 실패"):
        evaluate_model(model, **options)


def test_missing_data_before_call(options):
    model = Mock()
    options["data_yaml"] = options["data_yaml"].with_name("missing.yaml")
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        evaluate_model(model, **options)
    model.val.assert_not_called()


def test_labels_and_rounding(fake):
    assert format_metrics(extract_metrics(fake)).splitlines() == [
        "Precision: 0.0000", "Recall: 1.0000", "mAP@50: 0.9123",
        "mAP@75: 0.6300", "mAP@50:95: 0.4877",
    ]


def test_json_precision(fake, tmp_path):
    path = tmp_path / "metrics.json"
    save_metrics(extract_metrics(fake), path)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "precision": 0, "recall": 1, "map50": 0.9123456789,
        "map75": 0.63, "map50_95": 0.487654321,
    }


def test_valid_metrics_cannot_replace_previous_run(fake, tmp_path):
    path = tmp_path / "metrics.json"
    path.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        save_metrics(extract_metrics(fake), path)
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
def test_invalid_save_preserves_file(fake, tmp_path, bad):
    path = tmp_path / "metrics.json"
    path.write_text("{}", encoding="utf-8")
    metrics = extract_metrics(fake)
    # 생성 시 검사를 우회한 손상 객체로 저장 직전 방어를 검증한다.
    object.__setattr__(metrics, "map75", bad)
    with pytest.raises(ValueError, match="map75"):
        save_metrics(metrics, path)
    assert path.read_text(encoding="utf-8") == "{}"


def test_import_without_model_runtime(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    script = """
import sys
sys.path.insert(0, sys.argv[1])
def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {"torch", "ultralytics"}:
        raise RuntimeError(args[0])
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(event)
def check_call(frame, event, arg):
    if event == "call" and frame.f_code.co_name in {"evaluate_model", "val"}:
        raise RuntimeError("평가 호출")
sys.addaudithook(guard)
sys.setprofile(check_call)
import pill_detection.evaluate
sys.setprofile(None)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(src)],
                   cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())
