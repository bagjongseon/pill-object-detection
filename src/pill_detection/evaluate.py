"""검증셋의 객체 탐지 지표를 추출하고 표시·저장한다."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from pathlib import Path


# 내부 이름, Ultralytics Metric 속성, 표시 이름
# https://docs.ultralytics.com/reference/utils/metrics/#ultralytics.utils.metrics.Metric
_METRICS = (
    ("precision", "mp", "Precision"),
    ("recall", "mr", "Recall"),
    ("map50", "map50", "mAP@50"),
    ("map75", "map75", "mAP@75"),
    ("map50_95", "map", "mAP@50:95"),
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """클래스 평균 정밀도·재현율과 IoU 0.50, 0.75, 0.50~0.95(간격 0.05)의 mAP."""

    precision: float
    recall: float
    map50: float
    map75: float
    map50_95: float

    def __post_init__(self):
        for name, _, _ in _METRICS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name}: 불리언을 제외한 실수 값이 필요합니다.")
            if not 0 <= value <= 1 or not isfinite(value):
                raise ValueError(f"{name}: 0 이상 1 이하의 유한한 값이 필요합니다.")
            object.__setattr__(self, name, float(value))


def extract_metrics(result) -> EvaluationMetrics:
    """이미 계산된 box 지표를 읽는다. 누락된 값은 추정하지 않는다."""
    try:
        box = result.box
    except AttributeError as exc:
        raise ValueError("평가 결과에 box 속성이 없습니다.") from exc

    values = {}
    for name, attr, _ in _METRICS:
        try:
            values[name] = getattr(box, attr)
        except AttributeError as exc:
            raise ValueError(f"필수 평가 속성 누락: box.{attr} ({name})") from exc
    return EvaluationMetrics(**values)


@dataclass(frozen=True)
class EvaluationResult:
    """요청한 모델 식별자와 실제로 전달한 검증 인자를 지표와 함께 보관한다."""

    model_ref: str
    data: str
    imgsz: int
    batch: int
    split: str
    metrics: EvaluationMetrics


def evaluate_model(model, *, model_ref: str, data_yaml: str | Path,
                   image_size: int, batch_size: int) -> EvaluationResult:
    """전달받은 모델의 검증셋만 평가한다. 추론용 임계값을 주입하지 않는다."""
    if not isinstance(model_ref, str) or not model_ref.strip():
        raise ValueError("평가 대상 model_ref를 지정하세요.")
    path = Path(data_yaml).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"평가 데이터 설정 파일이 없습니다: {path}")
    for name, value in (("image_size", image_size), ("batch_size", batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}: 양의 정수가 필요합니다.")
    args = dict(data=str(path), split="val", imgsz=image_size, batch=batch_size)
    metrics = extract_metrics(model.val(**args))
    return EvaluationResult(model_ref=model_ref, metrics=metrics, **args)


def format_metrics(metrics: EvaluationMetrics) -> str:
    return "\n".join(f"{label}: {getattr(metrics, key):.4f}" for key, _, label in _METRICS)


def save_metrics(metrics: EvaluationMetrics, path: str | Path) -> None:
    """표시용 반올림 없이 검증된 지표만 JSON으로 쓴다."""
    checked = EvaluationMetrics(**asdict(metrics))
    payload = json.dumps(asdict(checked), allow_nan=False, indent=2)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
