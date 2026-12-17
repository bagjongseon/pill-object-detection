"""모델 실행 없이 만든 가상 예측으로 변환과 후처리를 검사한다."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pill_detection.config import InferenceConfig, load_config
from pill_detection.inference import (
    Prediction, normalize_results, postprocess, predict, xyxy_to_xywh,
)


def detection(image="a", cls=0, score=0.5, box=(1, 2, 8, 9)):
    return Prediction(image, cls, score, box, 20, 10)


def test_fractional_conversion():
    assert xyxy_to_xywh([1.125, 2.25, 20, 10], 20, 10) == (1.125, 2.25, 18.875, 7.75)


@pytest.mark.parametrize("box", [
    [1, 2, 3], [1, 2, True, 5], [0, 0, "2", 3], [0, 0, float("inf"), 5],
    [float("nan"), 1, 2, 3], [1, 1, 1, 3], [1, 2, 3, 2], [4, 3, 2, 7],
    [-1, 0, 1, 1], [0, 0, 21, 10], [0, 0, 20, 11],
])
def test_bad_box(box):
    with pytest.raises(ValueError, match="xyxy"):
        detection(box=box)


@pytest.mark.parametrize("score", [True, "0.2", -0.1, 1.1, float("nan"), float("inf")])
def test_score(score):
    with pytest.raises(ValueError, match="score"):
        detection(score=score)


@pytest.mark.parametrize("cls", [True, -1, 1.2, "0"])
def test_bad_class(cls):
    with pytest.raises(ValueError, match="class_id"):
        detection(cls=cls)


def test_bad_metadata_and_mismatched_arrays():
    with pytest.raises(ValueError, match="image_id"):
        detection(image=" ")
    raw = SimpleNamespace(path="a.jpg", orig_shape=(0, 20),
                          boxes=SimpleNamespace(cls=[0], conf=[], xyxy=[]))
    with pytest.raises(ValueError, match="이미지"):
        normalize_results([raw])
    raw.orig_shape = (10, 20)
    with pytest.raises(ValueError, match="zip"):
        normalize_results([raw])
    raw.boxes.cls = []
    assert normalize_results([raw]) == ((), {"a": (20, 10)})
    with pytest.raises(ValueError, match="중복"):
        normalize_results([raw, raw])


def test_custom_settings_forwarded():
    base = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    config = replace(base, image_size=640, inference=InferenceConfig(0.43, 7, True))
    model = Mock()
    model.predict.return_value = []
    result = predict(model, model_ref="가상 모델", source=Path("other"), config=config)
    model.predict.assert_called_once_with(source="other", imgsz=640, conf=0.43,
                                          max_det=7, augment=True)
    assert result.settings == config.inference and result.predictions == ()


def test_predict_failure():
    model = Mock()
    model.predict.side_effect = RuntimeError("가상 추론 실패")
    config = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    with pytest.raises(RuntimeError, match="가상 추론 실패"):
        predict(model, model_ref="fake", source="images", config=config)


def test_per_image_ranking_and_ties():
    a, b = detection(cls=1), detection(cls=0)
    c = detection(box=(2, 2, 8, 9))
    d, e = detection("b", score=0), detection("b", score=1)
    items = [a, c, d, e, b]
    assert postprocess(items, max_detections=3).removed_count == 0
    with pytest.raises(ValueError, match="a.*3.*1"):
        postprocess(items, max_detections=1)
    for source in (items, items[::-1]):
        selection = postprocess(source, max_detections=1, policy="top_k")
        assert selection.kept == (b, e)
        assert selection.removed_count == 3
    assert items == [a, c, d, e, b]
    with pytest.raises(ValueError, match="정책"):
        postprocess(items, max_detections=1, policy="auto")
    with pytest.raises(ValueError, match="max_detections"):
        postprocess(items, max_detections=0)
