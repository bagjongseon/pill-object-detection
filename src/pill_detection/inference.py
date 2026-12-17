"""모델이 반환한 픽셀 좌표를 표준화하고 이미지별 개수를 제한한다."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import Config, InferenceConfig
from .data.validation import to_yolo_box, validate_size


def check_image_id(key):
    if not isinstance(key, str) or not key or key != key.strip():
        raise ValueError("image_id는 앞뒤 공백 없는 문자열이어야 합니다.")


def check_score(score):
    if type(score) not in (float, int) or not 0 <= score <= 1:
        raise ValueError("score는 0 이상 1 이하의 유한한 숫자여야 합니다.")


def xyxy_to_xywh(xyxy, width, height):
    """픽셀 단위 좌상단·우하단을 좌상단·너비·높이로 변환한다."""
    validate_size(width, height)
    if not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4:
        raise ValueError("xyxy 좌표는 네 개여야 합니다.")
    if any(type(v) not in (int, float) for v in xyxy):
        raise ValueError("xyxy 좌표는 숫자여야 합니다.")
    x1, y1, x2, y2 = xyxy
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("xyxy 좌표의 순서, 유한성 또는 이미지 경계 오류입니다.")
    xywh = (x1, y1, x2 - x1, y2 - y1)
    to_yolo_box(xywh, width, height)
    return xywh


@dataclass(frozen=True)
class Prediction:
    image_id: str
    class_id: int
    score: float
    xyxy: tuple[float, float, float, float]
    width: int
    height: int

    def __post_init__(self):
        check_image_id(self.image_id)
        if type(self.class_id) is not int or self.class_id < 0:
            raise ValueError("class_id는 0 이상의 정수여야 합니다.")
        check_score(self.score)
        xyxy_to_xywh(self.xyxy, self.width, self.height)
        object.__setattr__(self, "xyxy", tuple(self.xyxy))


@dataclass(frozen=True)
class InferenceResult:
    model_ref: str
    source: str
    image_size: int
    settings: InferenceConfig
    sizes: dict[str, tuple[int, int]]
    predictions: tuple[Prediction, ...]


def _values(array):
    return array.tolist() if hasattr(array, "tolist") else array


def normalize_results(results):
    """Results.path의 파일명에서 확장자만 제거한다. orig_shape 순서는 높이, 너비다."""
    predictions, sizes = [], {}
    for result in results:
        key = Path(result.path).stem
        check_image_id(key)
        if key in sizes:
            raise ValueError(f"중복 image_id: {key}")
        height, width = result.orig_shape
        validate_size(width, height)
        sizes[key] = (width, height)
        boxes = result.boxes
        if boxes is None:
            raise ValueError(f"{key}: 탐지 boxes 속성에 결과가 없습니다.")
        for cls, score, coords in zip(_values(boxes.cls), _values(boxes.conf),
                                      _values(boxes.xyxy), strict=True):
            # 텐서의 실수형 클래스 번호는 정수와 정확히 같은 경우만 허용한다.
            if type(cls) is float and cls.is_integer():
                cls = int(cls)
            predictions.append(Prediction(key, cls, score, coords, width, height))
    return tuple(predictions), sizes


def predict(model, *, model_ref: str, source: str | Path, config: Config) -> InferenceResult:
    if not isinstance(model_ref, str) or not model_ref.strip():
        raise ValueError("요청 모델 식별자가 필요합니다.")
    if not isinstance(source, (str, Path)) or not str(source).strip():
        raise ValueError("추론 입력 경로가 필요합니다.")
    settings = config.inference
    results = model.predict(source=str(source), imgsz=config.image_size,
                            conf=settings.confidence, max_det=settings.max_detections,
                            augment=settings.tta)
    predictions, sizes = normalize_results(results)
    return InferenceResult(model_ref, str(source), config.image_size, settings, sizes, predictions)


@dataclass(frozen=True)
class Selection:
    original: tuple[Prediction, ...]
    kept: tuple[Prediction, ...]

    @property
    def removed_count(self):
        return len(self.original) - len(self.kept)


def check_limit(limit):
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_detections는 양의 정수여야 합니다.")


def postprocess(predictions, *, max_detections: int, policy="strict") -> Selection:
    check_limit(max_detections)
    if policy not in ("strict", "top_k"):
        raise ValueError("정책은 strict 또는 top_k여야 합니다.")
    original = tuple(predictions)
    groups = defaultdict(list)
    for item in original:
        groups[item.image_id].append(item)
    kept = []
    for key in sorted(groups):
        group = groups[key]
        if len(group) > max_detections and policy == "strict":
            raise ValueError(f"{key}: 탐지 {len(group)}건, 최대 {max_detections}건 초과")
        ranked = sorted(group, key=lambda p: (-p.score, p.class_id, p.xyxy))
        kept.extend(ranked[:max_detections])
    return Selection(original, tuple(kept))
