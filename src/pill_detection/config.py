"""실행 설정을 읽고 모델을 만들기 전에 입력 오류를 검사한다."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml


SUPPORTED = {"yolo11": ("n", "s", "m", "l", "x"), "rtdetr": ("l",)}


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("중복된 YAML 설정 키가 있습니다.")
        return result


@dataclass(frozen=True)
class ModelConfig:
    family: str
    size: str
    checkpoint: Path | None = None

    def validate(self):
        if not isinstance(self.family, str) or self.family not in SUPPORTED:
            raise ValueError("model.family는 yolo11 또는 rtdetr여야 합니다.")
        if self.size not in SUPPORTED[self.family]:
            raise ValueError(f"model.size 허용값 ({self.family}): {SUPPORTED[self.family]}")
        if self.checkpoint is not None:
            if not isinstance(self.checkpoint, Path) or not self.checkpoint.is_file():
                raise ValueError(f"model.checkpoint 파일을 찾을 수 없습니다: {self.checkpoint}")


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    seed: int
    mosaic: float
    degrees: float

    def __post_init__(self):
        _integer("train.batch_size", self.batch_size)
        _integer("train.epochs", self.epochs)
        _integer("train.seed", self.seed, minimum=0)
        _number("train.learning_rate", self.learning_rate, 1, positive=True)
        _number("train.weight_decay", self.weight_decay, 1)
        _number("train.mosaic", self.mosaic, 1)
        _number("train.degrees", self.degrees, 180)
        if not isinstance(self.optimizer, str) or not self.optimizer.strip():
            raise ValueError("train.optimizer는 비어 있지 않은 문자열이어야 합니다.")


@dataclass(frozen=True)
class InferenceConfig:
    confidence: float
    max_detections: int
    tta: bool

    def __post_init__(self):
        _integer("inference.max_detections", self.max_detections)
        _number("inference.confidence", self.confidence, 1)
        if type(self.tta) is not bool:
            raise ValueError("inference.tta는 true 또는 false여야 합니다.")


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    image_size: int
    train: TrainConfig
    inference: InferenceConfig

    def __post_init__(self):
        for name, schema in (("model", ModelConfig), ("train", TrainConfig),
                             ("inference", InferenceConfig)):
            if not isinstance(getattr(self, name), schema):
                raise TypeError(f"{name} 설정의 자료형이 잘못되었습니다.")
        self.model.validate()
        _integer("image_size", self.image_size)


def _check_keys(data, name, schema, optional=()):
    if not isinstance(data, dict):
        raise ValueError(f"{name} 설정은 키와 값으로 구성해야 합니다.")
    expected = {field.name for field in fields(schema)}
    for key in sorted(expected - data.keys() - set(optional)):
        raise ValueError(f"필수 설정 누락: {name}.{key}")
    for key in data.keys() - expected:
        raise ValueError(f"알 수 없는 설정: {name}.{key}")


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 값은 {minimum} 이상의 정수여야 합니다.")


def _number(name, value, upper, *, positive=False):
    if (type(value) not in (float, int) or not 0 <= value <= upper
            or not isfinite(value) or (positive and value == 0)):
        lower = "0 초과" if positive else "0 이상"
        raise ValueError(f"{name} 값은 {lower} {upper} 이하의 유한한 숫자여야 합니다.")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 문법 오류: {path}") from exc

    _check_keys(data, "config", Config)
    model = data["model"]
    _check_keys(model, "model", ModelConfig, optional=("checkpoint",))
    checkpoint = model.get("checkpoint")
    if checkpoint is not None:
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("model.checkpoint는 비어 있지 않은 경로 문자열이어야 합니다.")
        model["checkpoint"] = (path.parent / checkpoint).resolve()
    requested = ModelConfig(**model)

    _check_keys(data["train"], "train", TrainConfig)
    _check_keys(data["inference"], "inference", InferenceConfig)
    train = TrainConfig(**data["train"])
    inference = InferenceConfig(**data["inference"])
    return Config(requested, data["image_size"], train, inference)
