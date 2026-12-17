"""기존 팀의 8열 형식을 참고한 픽셀 xywh 제출 데이터 검사와 저장."""

import csv
from collections import Counter
from pathlib import Path

from .data.class_mapping import ClassMapping
from .data.validation import to_yolo_box, validate_size
from .inference import (
    Selection, check_image_id, check_limit, check_score, postprocess, xyxy_to_xywh,
)

COLUMNS = ("annotation_id", "image_id", "category_id", "bbox_x", "bbox_y",
           "bbox_w", "bbox_h", "score")


def validate_rows(rows, *, mapping: ClassMapping, sizes, max_detections: int):
    """CSV로 변환하기 전 숫자 자료형이 보존된 행을 검사한다."""
    check_limit(max_detections)
    for key, size in sizes.items():
        check_image_id(key)
        validate_size(*size)
    ids, seen = set(), set()
    counts = Counter()
    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError("제출 컬럼 또는 순서가 잘못되었습니다.")
        if any(v is None or v == "" for v in row.values()):
            raise ValueError("필수 제출값 누락")
        index, key, category, x, y, w, h, score = row.values()
        if type(index) is not int or index < 1 or index in ids:
            raise ValueError(f"잘못되거나 중복된 annotation_id: {index}")
        ids.add(index)
        check_image_id(key)
        if key not in sizes:
            raise ValueError(f"미등록 image_id: {key}")
        mapping.to_class(category)
        check_score(score)
        to_yolo_box((x, y, w, h), *sizes[key])
        signature = (key, category, x, y, w, h, score)
        if signature in seen:
            raise ValueError(f"{key}: 완전히 동일한 예측 중복")
        seen.add(signature)
        counts[key] += 1
    for key, count in counts.items():
        if count > max_detections:
            raise ValueError(f"{key}: 탐지 {count}건, 최대 {max_detections}건 초과")


def save_submission(path: str | Path, predictions, *, mapping: ClassMapping,
                    sizes: dict[str, tuple[int, int]], max_detections: int,
                    policy="strict") -> Selection:
    """저장한 매핑을 복원해 전달한다. 검출이 없는 이미지에는 행을 만들지 않는다."""
    original = tuple(predictions)
    seen = set()
    for item in original:
        if item.image_id not in sizes:
            raise ValueError(f"미등록 image_id: {item.image_id}")
        if sizes[item.image_id] != (item.width, item.height):
            raise ValueError(f"{item.image_id}: 이미지 크기 불일치")
        mapping.to_category(item.class_id)
        if item in seen:
            raise ValueError(f"{item.image_id}: 완전히 동일한 예측 중복")
        seen.add(item)

    selection = postprocess(original, max_detections=max_detections, policy=policy)
    rows = []
    for index, item in enumerate(selection.kept, 1):
        category = mapping.to_category(item.class_id)
        box = xyxy_to_xywh(item.xyxy, item.width, item.height)
        values = (index, item.image_id, category, *box, item.score)
        rows.append(dict(zip(COLUMNS, values, strict=True)))

    validate_rows(rows, mapping=mapping, sizes=sizes, max_detections=max_detections)
    with Path(path).open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return selection
