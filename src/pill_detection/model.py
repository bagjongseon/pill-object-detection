"""요청한 모델 설정을 가중치와 생성자에 연결한다."""

from collections.abc import Callable, Mapping

from .config import ModelConfig


def resolve_weights(config: ModelConfig) -> str:
    config.validate()
    if config.checkpoint is not None:
        return str(config.checkpoint.resolve())
    if config.family == "yolo11":
        return f"yolo11{config.size}.pt"
    return f"rtdetr-{config.size}.pt"


def create_model(
    config: ModelConfig,
    *,
    constructors: Mapping[str, Callable[[str], object]] | None = None,
) -> object:
    """실제 체크포인트의 구조와 요청한 계열·크기의 일치 여부는 확인하지 않는다."""
    weights = resolve_weights(config)
    if constructors is None:
        from ultralytics import RTDETR, YOLO

        constructors = {"yolo11": YOLO, "rtdetr": RTDETR}
    return constructors[config.family](weights)
