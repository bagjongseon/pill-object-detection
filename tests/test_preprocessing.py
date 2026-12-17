"""가상 이미지 메타데이터로만 분할 및 저장 흐름을 검증한다."""

import json

import pytest

from pill_detection.data.class_mapping import ClassMapping
from pill_detection.data.preprocessing import preprocess, split_ids


def test_split_independent_of_order():
    ids = ["img3", "img1", "img2", "img5", "img4"]
    first = split_ids(ids, seed=42, val_ratio=0.25)
    for other in (ids, ids[::-1]):
        assert split_ids(other, seed=42, val_ratio=0.25) == first
    assert first["val_count"] == 2
    assert not set(first["train"]) & set(first["val"])
    assert sorted(first["train"] + first["val"]) == sorted(ids)


@pytest.mark.parametrize("ratio", [0, 1, -0.1, float("nan"), "0.2"])
def test_ratio(ratio):
    with pytest.raises(ValueError, match="val_ratio"):
        split_ids(["a", "b"], seed=42, val_ratio=ratio)


def test_insufficient_data_and_duplicates():
    for ids in ([], ["a"], ["a", "b"]):
        with pytest.raises(ValueError, match="부족"):
            split_ids(ids, seed=42, val_ratio=0.9)
    with pytest.raises(ValueError, match="중복"):
        split_ids(["a", "b", "a"], seed=42, val_ratio=0.2)
    with pytest.raises(ValueError, match="seed"):
        split_ids(["a", "b"], seed=True, val_ratio=0.2)


def test_synthetic_pipeline_and_previous_output(tmp_path):
    categories = [{"id": 55, "name": "가"}, {"id": 9, "name": "나"}]
    good = {"category_id": 55, "bbox": [10, 5, 20, 10]}
    bad = {"category_id": 99, "bbox": [-1, 0, 2, 2]}
    records = [dict(image_id=key, width=40, height=20, annotations=[good])
               for key in ("a", "b", "c", "d")]
    records.extend([dict(records[0], image_id="e", annotations=[good, bad]), "{"])
    output = tmp_path / "first"

    def run(folder):
        return preprocess(records, categories, output_dir=folder, seed=42, val_ratio=0.25)

    def read(name):
        return json.loads((output / name).read_text(encoding="utf-8"))

    manifest = run(output)
    assert read("manifest.json") == manifest
    assert (manifest["seed"], manifest["val_ratio"]) == (42, 0.25)
    assert (manifest["train_count"], manifest["val_count"]) == (3, 1)
    labels = read("labels.json")
    assert sorted(manifest["train"] + manifest["val"]) == sorted(labels) == list("abcd")
    assert labels["a"] == [[1, 0.5, 0.5, 0.5, 0.5]]
    assert ClassMapping.load(output / "class_mapping.json").to_category(1) == 55
    report = read("validation_report.json")
    assert report["input_format"] == "synthetic-v1"
    assert (report["total"], report["valid"], report["excluded"]) == (6, 4, 2)
    assert report["error_count"] == 3
    assert report["errors_by_type"] == {"unknown_category": 1, "invalid_box": 1, "invalid_json": 1}
    excluded = report["records"][4]
    assert excluded["image_id"] == "e" and not excluded["accepted"]
    assert all("annotations[1]" in e["detail"] for e in excluded["errors"])

    previous = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(FileExistsError):
        run(output)
    assert run(tmp_path / "second") == manifest
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous


def test_duplicate_before_writing(tmp_path):
    row = {"image_id": "same", "width": 10, "height": 10,
           "annotations": [{"category_id": 9, "bbox": [0, 0, 2, 2]}]}
    with pytest.raises(ValueError, match="중복"):
        preprocess([row, row], [{"id": 9, "name": "나"}],
                   output_dir=tmp_path / "new", seed=1, val_ratio=0.5)
    assert not (tmp_path / "new").exists()
