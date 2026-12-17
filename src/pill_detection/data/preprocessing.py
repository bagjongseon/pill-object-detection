"""가상 데이터의 검증 결과와 재현 가능한 분할 목록을 실행별로 저장한다."""

import json
from math import ceil
from pathlib import Path
from random import Random

from .class_mapping import ClassMapping
from .validation import validate_records


def split_ids(image_ids, *, seed: int, val_ratio: float):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed는 0 이상의 정수여야 합니다.")
    if type(val_ratio) not in (int, float) or not 0 < val_ratio < 1:
        raise ValueError("val_ratio는 0 초과 1 미만이어야 합니다.")
    if isinstance(image_ids, (str, bytes)):
        raise TypeError("이미지 식별자 목록이 필요합니다.")
    ids = list(image_ids)
    if any(not isinstance(key, str) or not key or key.strip() != key for key in ids):
        raise ValueError("유효하지 않은 image_id입니다.")
    expected = set(ids)
    if len(expected) != len(ids):
        raise ValueError("중복 image_id가 있습니다.")
    count = ceil(len(ids) * val_ratio)
    if not 0 < count < len(ids):
        raise ValueError("해당 비율로 두 집합을 구성하기에는 이미지가 부족합니다.")

    ids.sort()
    Random(seed).shuffle(ids)
    val, train = ids[:count], ids[count:]
    if set(train) & set(val) or set(train) | set(val) != expected:
        raise RuntimeError("분할 결과에 중복 또는 누락이 있습니다.")
    return {
        "seed": seed, "val_ratio": val_ratio,
        "train_count": len(train), "val_count": len(val),
        "train": train, "val": val,
    }


def preprocess(records, categories, *, output_dir: str | Path, seed: int, val_ratio: float):
    """새 실행 폴더에 매핑, 유효 라벨, 분할 목록과 검사 보고서를 저장한다."""
    mapping = ClassMapping(categories)
    labels, report = validate_records(records, mapping)
    manifest = split_ids(labels.keys(), seed=seed, val_ratio=val_ratio)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    mapping.save(output / "class_mapping.json")
    for filename, data in (
        ("labels.json", {key: labels[key] for key in sorted(labels)}),
        ("manifest.json", manifest),
        ("validation_report.json", report.summary()),
    ):
        with (output / filename).open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
    return manifest
