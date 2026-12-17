"""가상 카테고리의 ID 대응 및 저장 검증."""

import json

import pytest

from pill_detection.data.class_mapping import ClassMapping

CATEGORIES = [{"id": 40, "name": "가"}, {"id": 3, "name": "나"}]


def test_numeric_order_and_round_trip(tmp_path):
    path = tmp_path / "mapping.json"
    mapping = ClassMapping(CATEGORIES)
    mapping.save(path)
    for current in (mapping, ClassMapping(CATEGORIES[::-1]), ClassMapping.load(path)):
        assert [current.to_class(i) for i in (3, 40)] == [0, 1]
        assert [current.to_category(i) for i in (0, 1)] == [3, 40]
    assert json.loads(path.read_text(encoding="utf-8"))[0]["name"] == "나"


@pytest.mark.parametrize(("name", "reason"), [("가", "중복"), ("다", "충돌")])
def test_duplicate(name, reason):
    with pytest.raises(ValueError, match=reason):
        ClassMapping(CATEGORIES + [{"id": 40, "name": name}])


@pytest.mark.parametrize("key", ["03", True, -1, 3.0])
def test_invalid_id(key):
    with pytest.raises(ValueError, match="category_id"):
        ClassMapping([{"id": key, "name": "가"}])


def test_unknown_ids():
    mapping = ClassMapping(CATEGORIES)
    with pytest.raises(KeyError, match="category_id"):
        mapping.to_class(4)
    with pytest.raises(KeyError, match="class_id"):
        mapping.to_category(2)
    with pytest.raises(ValueError, match="class_id"):
        mapping.to_category(False)


@pytest.mark.parametrize("text", [
    "{", "[]", "{}", '[{"id":4,"name":"a","class_id":1}]',
    '[{"id":4,"name":"a","class_id":0,"class_id":0}]',
    '[{"id":4,"name":"a","class_id":1},{"id":6,"name":"b","class_id":0}]',
])
def test_corrupt_mapping(tmp_path, text):
    file = tmp_path / "map.json"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        ClassMapping.load(file)
