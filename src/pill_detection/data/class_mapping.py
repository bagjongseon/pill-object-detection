"""정수 카테고리 ID의 오름차순으로 모델 클래스 번호를 부여한다."""

import json
from pathlib import Path


def _check_id(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field}는 0 이상의 정수여야 합니다: {value!r}")


def unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 키 중복: {key}")
        result[key] = value
    return result


class ClassMapping:
    def __init__(self, categories):
        if not isinstance(categories, list) or not categories:
            raise ValueError("비어 있지 않은 카테고리 목록이 필요합니다.")
        names = {}
        for item in categories:
            if not isinstance(item, dict):
                raise ValueError("카테고리 항목은 객체여야 합니다.")
            key, name = item.get("id"), item.get("name")
            _check_id(key, "category_id")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"카테고리 {key}의 이름이 필요합니다.")
            if key in names:
                reason = "중복" if names[key] == name else "이름 충돌"
                raise ValueError(f"카테고리 {key} {reason}")
            names[key] = name
        self._ids = tuple(sorted(names))
        self._classes = {key: i for i, key in enumerate(self._ids)}
        self._names = names

    def to_class(self, category_id: int) -> int:
        _check_id(category_id, "category_id")
        if category_id not in self._classes:
            raise KeyError(f"등록되지 않은 category_id: {category_id}")
        return self._classes[category_id]

    def to_category(self, class_id: int) -> int:
        _check_id(class_id, "class_id")
        if class_id >= len(self._ids):
            raise KeyError(f"등록되지 않은 class_id: {class_id}")
        return self._ids[class_id]

    def save(self, path: str | Path):
        rows = [{"id": key, "name": self._names[key], "class_id": i}
                for i, key in enumerate(self._ids)]
        with Path(path).open("x", encoding="utf-8") as out:
            json.dump(rows, out, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path):
        try:
            rows = json.loads(Path(path).read_text(encoding="utf-8"),
                              object_pairs_hook=unique_json_keys)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"손상된 매핑 JSON: {path}") from exc
        mapping = cls(rows)
        for row in rows:
            index = row.get("class_id")
            _check_id(index, "class_id")
            if mapping.to_class(row["id"]) != index:
                raise ValueError("class_id가 연속적이지 않거나 정렬 기준과 다릅니다.")
        return mapping
