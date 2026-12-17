"""가상 모델과 가상 카테고리만 사용한다. 점수는 실제 탐지 결과가 아니다."""

import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pill_detection.config import load_config
from pill_detection.data.class_mapping import ClassMapping
from pill_detection.inference import Prediction, predict
from pill_detection.submission import COLUMNS, save_submission, validate_rows


@pytest.fixture
def options(tmp_path):
    path = tmp_path / "class_mapping.json"
    ClassMapping([{"id": 55, "name": "가"}, {"id": 9, "name": "나"}]).save(path)
    return dict(mapping=ClassMapping.load(path), sizes={"001": (40, 20)}, max_detections=1)


def row():
    return dict(zip(COLUMNS, (1, "001", 9, 1, 2, 3, 4, 0.6), strict=True))


@pytest.mark.parametrize(("field", "value", "error"), [
    ("annotation_id", None, ValueError), ("image_id", "1", ValueError),
    ("category_id", 88, KeyError), ("category_id", "9", ValueError),
    ("score", float("nan"), ValueError), ("score", 2, ValueError),
    ("bbox_w", 0, ValueError), ("bbox_h", 19, ValueError),
    ("bbox_x", float("inf"), ValueError), ("bbox_y", True, ValueError),
])
def test_invalid_row(options, field, value, error):
    with pytest.raises(error):
        validate_rows([{**row(), field: value}], **options)


def test_schema_and_duplicates(options):
    first = row()
    for invalid in (dict(reversed(list(first.items()))), {"score": 1}):
        with pytest.raises(ValueError, match="컬럼"):
            validate_rows([invalid], **options)
    with pytest.raises(ValueError, match="annotation_id"):
        validate_rows([first, dict(first, score=0.7)], **options)
    with pytest.raises(ValueError, match="예측 중복"):
        validate_rows([first, dict(first, annotation_id=2)], **options)
    with pytest.raises(ValueError, match="초과"):
        validate_rows([first, dict(first, annotation_id=2, score=0.7)], **options)


def test_no_detections_and_existing_file(tmp_path, options):
    path = tmp_path / "empty.csv"
    save_submission(path, [], **options)
    before = path.read_bytes()
    assert path.read_text().splitlines() == [",".join(COLUMNS)]
    with pytest.raises(FileExistsError):
        save_submission(path, [], **options)
    with pytest.raises(KeyError):
        save_submission(path, [Prediction("001", 3, 1, (1, 2, 5, 6), 40, 20)], **options)
    assert path.read_bytes() == before


def test_validate_before_top_k(tmp_path, options):
    path = tmp_path / "reject.csv"
    good = Prediction("001", 0, 1, (0, 0, 3, 4), 40, 20)
    for invalid, error in [
        (Prediction("001", 7, 0.1, good.xyxy, 40, 20), KeyError),
        (Prediction("1", 0, 0.1, good.xyxy, 40, 20), ValueError),
        (Prediction("001", 0, 0.1, good.xyxy, 20, 40), ValueError),
        (good, ValueError),
    ]:
        with pytest.raises(error):
            save_submission(path, [good, invalid], policy="top_k", **options)
        assert not path.exists()


def fake_result(key, classes, scores, coords):
    def tensor(values):
        return Mock(tolist=Mock(return_value=values))
    boxes = SimpleNamespace(cls=tensor(classes), conf=tensor(scores), xyxy=tensor(coords))
    return SimpleNamespace(path=f"{key}.jpg", orig_shape=(20, 40), boxes=boxes)


def test_pipeline(tmp_path, options):
    model = Mock()
    model.predict.return_value = [
        fake_result("001", [1., 0., 0., 1., 0.], [0.95, 0.45, 0.85, 0.65, 0.75],
                    [[1.25, 2.5, 9.75, 8.25], [1, 2, 3, 4], [3, 4, 8, 9],
                     [5, 6, 7, 8], [10, 2, 15, 7]]),
        fake_result("1", [0.], [0.9], [[0, 0, 40, 20]]),
        fake_result("empty", [], [], []),
    ]
    config = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    result = predict(model, source="images", model_ref="가상 모델", config=config)
    assert result.settings == config.inference and result.image_size == 1280
    assert len(result.predictions) == 6 and len(result.sizes) == 3
    kwargs = dict(mapping=options["mapping"], sizes=result.sizes,
                  max_detections=result.settings.max_detections)
    path = tmp_path / "sample.csv"
    with pytest.raises(ValueError, match="001.*5.*4"):
        save_submission(path, result.predictions, **kwargs)
    assert not path.exists()
    selected = save_submission(path, result.predictions, **kwargs, policy="top_k")
    assert selected.original == result.predictions and selected.removed_count == 1
    assert len(selected.kept) == 5
    content = path.read_text(encoding="utf-8")
    print(content)
    rows = list(csv.reader(content.splitlines()))
    assert rows[0] == "annotation_id,image_id,category_id,bbox_x,bbox_y,bbox_w,bbox_h,score".split(",")
    assert rows[1] == ["1", "001", "55", "1.25", "2.5", "8.5", "5.75", "0.95"]
    assert rows[-1][:3] == ["5", "1", "9"]
    assert [r[-1] for r in rows[1:]] == ["0.95", "0.85", "0.75", "0.65", "0.9"]
    second = tmp_path / "reversed.csv"
    save_submission(second, reversed(result.predictions), **kwargs, policy="top_k")
    assert second.read_bytes() == path.read_bytes()
    model.predict.assert_called_once_with(source="images", imgsz=1280, conf=0.25,
                                          max_det=4, augment=False)
    model.val.assert_not_called()


def test_pipeline_bad_coordinates(tmp_path):
    model = Mock()
    model.predict.return_value = [fake_result("bad", [0.], [0.9], [[2, 1, 41, 8]])]
    config = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    with pytest.raises(ValueError, match="경계"):
        predict(model, source="images", model_ref="가상 모델", config=config)
    assert not list(tmp_path.iterdir())
