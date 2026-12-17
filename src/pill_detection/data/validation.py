"""가상 이미지 레코드와 좌상단 xywh 박스의 유효성을 검사한다."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite, ulp

from .class_mapping import ClassMapping, unique_json_keys


def validate_size(width, height):
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("이미지 너비와 높이는 양의 정수여야 합니다.")


def _coordinates(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("박스 좌표는 네 개여야 합니다.")
    if any(type(v) not in (int, float) or
           (type(v) is float and not isfinite(v)) for v in box):
        raise ValueError("박스 좌표는 유한한 숫자여야 합니다.")
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError("박스 너비와 높이는 양수여야 합니다.")
    return box


def validate_yolo_box(box):
    cx, cy, w, h = _coordinates(box)
    if not all(0 <= v <= 1 for v in box):
        raise ValueError("정규화 좌표는 0 이상 1 이하여야 합니다.")
    # 중심점 계산 후 경계를 복원할 때 발생하는 이진 실수 반올림만 허용한다.
    tolerance = 2 * ulp(1.0)
    for center, size in ((cx, w), (cy, h)):
        if center - size / 2 < -tolerance or center + size / 2 > 1 + tolerance:
            raise ValueError("정규화 박스의 가장자리가 이미지 경계를 벗어납니다.")


def to_yolo_box(box, width, height):
    validate_size(width, height)
    x, y, w, h = _coordinates(box)
    if x < 0 or y < 0:
        raise ValueError("시작 좌표는 음수일 수 없습니다.")
    if x + w > width or y + h > height:
        raise ValueError("원본 박스가 이미지 경계를 벗어납니다.")
    nw, nh = w / width, h / height
    normalized = (x / width + nw / 2, y / height + nh / 2, nw, nh)
    validate_yolo_box(normalized)
    return normalized


@dataclass(frozen=True)
class Issue:
    kind: str
    detail: str


@dataclass(frozen=True)
class RecordCheck:
    source_index: int
    image_id: str | None
    errors: list[Issue]


@dataclass
class ValidationReport:
    records: list[RecordCheck]

    def summary(self):
        counts = Counter(e.kind for row in self.records for e in row.errors)
        excluded = sum(bool(row.errors) for row in self.records)
        return {
            "input_format": "synthetic-v1",
            "total": len(self.records),
            "valid": len(self.records) - excluded,
            "excluded": excluded,
            "error_count": sum(counts.values()),
            "errors_by_type": dict(counts),
            "records": [dict(asdict(row), accepted=not row.errors) for row in self.records],
        }


class NoValidData(ValueError):
    def __init__(self, report):
        super().__init__("유효한 이미지가 없습니다.")
        self.report = report


def _check_record(raw, index, mapping):
    errors = []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, object_pairs_hook=unique_json_keys)
        except ValueError as exc:
            return RecordCheck(index, None, [Issue("invalid_json", str(exc))]), []
    if not isinstance(raw, dict):
        return RecordCheck(index, None, [Issue("invalid_record", "객체가 필요합니다.")]), []

    image_id = raw.get("image_id")
    if not isinstance(image_id, str) or not image_id.strip() or image_id != image_id.strip():
        errors.append(Issue("invalid_id", "image_id는 앞뒤 공백 없는 문자열이어야 합니다."))
        image_id = None

    size_ok = False
    for key in ("width", "height"):
        if key not in raw:
            errors.append(Issue("missing_field", f"{key} 누락"))
    if "width" in raw and "height" in raw:
        try:
            validate_size(raw["width"], raw["height"])
            size_ok = True
        except ValueError as exc:
            errors.append(Issue("invalid_size", str(exc)))

    annotations = raw.get("annotations")
    labels = []
    if not isinstance(annotations, list) or not annotations:
        errors.append(Issue("invalid_annotations", "비어 있지 않은 annotations 목록이 필요합니다."))
        return RecordCheck(index, image_id, errors), labels

    for i, ann in enumerate(annotations):
        prefix = f"annotations[{i}] "
        if not isinstance(ann, dict):
            errors.append(Issue("invalid_annotation", prefix + "객체가 필요합니다."))
            continue
        class_id = box = None
        if "category_id" not in ann:
            errors.append(Issue("missing_field", prefix + "category_id 누락"))
        else:
            try:
                class_id = mapping.to_class(ann["category_id"])
            except KeyError as exc:
                errors.append(Issue("unknown_category", prefix + exc.args[0]))
            except ValueError as exc:
                errors.append(Issue("invalid_category", prefix + str(exc)))
        if "bbox" not in ann:
            errors.append(Issue("missing_field", prefix + "bbox 누락"))
        else:
            try:
                if size_ok:
                    box = to_yolo_box(ann["bbox"], raw["width"], raw["height"])
                else:
                    # 크기를 몰라도 좌표 개수, 자료형과 면적은 독립적으로 확인한다.
                    _coordinates(ann["bbox"])
            except ValueError as exc:
                errors.append(Issue("invalid_box", prefix + str(exc)))
        if class_id is not None and box is not None:
            labels.append((class_id, *box))
    return RecordCheck(index, image_id, errors), labels


def validate_records(records, mapping: ClassMapping):
    """이미지 내 오류가 하나라도 있으면 해당 이미지의 라벨을 모두 제외한다."""
    if not isinstance(mapping, ClassMapping):
        raise TypeError("검증된 ClassMapping이 필요합니다.")
    if not isinstance(records, list):
        raise TypeError("이미지 레코드 목록이 필요합니다.")
    report = ValidationReport([])
    valid = {}
    seen = set()
    for index, raw in enumerate(records):
        row, labels = _check_record(raw, index, mapping)
        if row.image_id is not None:
            if row.image_id in seen:
                raise ValueError(f"중복 image_id: {row.image_id}")
            seen.add(row.image_id)
        report.records.append(row)
        if not row.errors:
            valid[row.image_id] = labels
    if not valid:
        raise NoValidData(report)
    return valid, report
