"""모든 레코드는 검증용 가상 데이터다."""

import json

import pytest

from pill_detection.data.class_mapping import ClassMapping
from pill_detection.data.validation import (
    NoValidData, to_yolo_box, validate_records, validate_yolo_box,
)


@pytest.mark.parametrize(("box", "expected"), [
    ([10, 5, 30, 20], (0.25, 0.3, 0.3, 0.4)),
    ([0, 0, 100, 50], (0.5, 0.5, 1, 1)),
    ([80, 40, 20, 10], (0.9, 0.9, 0.2, 0.2)),
])
def test_conversion(box, expected):
    assert to_yolo_box(box, 100, 50) == pytest.approx(expected)


@pytest.mark.parametrize("box", [
    [-1, 0, 2, 2], [0, -1, 2, 2], [9, 0, 2, 2], [0, 9, 2, 2],
    [0, 0, 0, 2], [0, 0, 2, 0], [0, 0, 1], [False, 0, 1, 1],
    [0, "1", 1, 1], [0, 0, float("nan"), 1], [0, 0, 1, float("inf")],
])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        to_yolo_box(box, 10, 10)


@pytest.mark.parametrize("size", [(0, 4), (4, -1), (True, 4), (4, 5.1)])
def test_bad_size(size):
    with pytest.raises(ValueError, match="이미지"):
        to_yolo_box([0, 0, 1, 1], *size)


@pytest.mark.parametrize("box", [
    (0.1, 0.5, 0.3, 0.2), (0.9, 0.5, 0.3, 0.2),
    (0.5, 0.1, 0.2, 0.3), (0.5, 0.9, 0.2, 0.3),
])
def test_edges_even_when_components_in_unit_interval(box):
    with pytest.raises(ValueError, match="가장자리"):
        validate_yolo_box(box)


def test_mixed_records():
    mapping = ClassMapping([{"id": 7, "name": "가"}])
    good = dict(image_id="a", width=10, height=10,
                annotations=[dict(category_id=7, bbox=[0, 0, 10, 10])])
    missing = dict(good, image_id="b")
    del missing["annotations"]
    records = [json.dumps(good), missing, dict(good, image_id="c", annotations=[{}]),
               dict(good, image_id=" "), "{", [], dict(good, image_id="d", width=0)]
    labels, report = validate_records(records, mapping)
    assert labels == {"a": [(0, 0.5, 0.5, 1, 1)]}
    summary = report.summary()
    assert (summary["total"], summary["valid"], summary["excluded"]) == (7, 1, 6)
    assert summary["error_count"] == 7
    assert summary["errors_by_type"] == {
        "invalid_annotations": 1, "missing_field": 2, "invalid_id": 1,
        "invalid_json": 1, "invalid_record": 1, "invalid_size": 1,
    }
    assert summary["records"][4]["source_index"] == 4


def test_all_invalid_retains_reasons():
    with pytest.raises(NoValidData) as caught:
        validate_records(["{"], ClassMapping([{"id": 7, "name": "가"}]))
    assert caught.value.report.summary()["errors_by_type"] == {"invalid_json": 1}


def test_duplicate_json_category_is_not_silently_reassigned():
    raw = ('{"image_id":"a","width":4,"height":4,"annotations":'
           '[{"category_id":99,"category_id":7,"bbox":[0,0,1,1]}]}')
    with pytest.raises(NoValidData) as caught:
        validate_records([raw], ClassMapping([{"id": 7, "name": "가"}]))
    assert caught.value.report.summary()["errors_by_type"] == {"invalid_json": 1}
