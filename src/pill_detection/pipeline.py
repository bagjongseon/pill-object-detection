"""실제 학습 없이 기존 모듈을 연결하는 합성 데이터 전용 실행 흐름."""

from dataclasses import asdict
from pathlib import Path

import yaml

from .config import load_config
from .data.class_mapping import ClassMapping
from .data.preprocessing import preprocess
from .demo import DemoModel, synthetic_data
from .evaluate import evaluate_model
from .experiment import (
    create_run, environment, error_message, save_status, sha256, utc_now, write_json,
)
from .inference import predict
from .model import create_model, resolve_weights
from .submission import save_submission


def run_demo(config_path, output_dir, *, run_id=None, policy="strict", overflow=False):
    config = load_config(config_path)
    folder = create_run(output_dir, run_id)
    summary = dict(run_id=folder.name, mode="demo", synthetic=True, status="running",
                   started_at=utc_now(), ended_at=None, seed=config.train.seed)
    save_status(folder, summary)
    stage = "configuration"
    try:
        if policy not in ("strict", "top_k"):
            raise ValueError("잘못된 정책")
        weights = resolve_weights(config.model)
        checkpoint = config.model.checkpoint
        ref = Path(weights).name
        applied = {
            "synthetic": True, "training_performed": False,
            "model": {"family": config.model.family, "size": config.model.size,
                      "weights": ref, "local": checkpoint is not None},
            "split": {"seed": config.train.seed, "val_ratio": 0.25},
            "evaluation": {"batch": config.train.batch_size, "imgsz": config.image_size},
            "inference": {"imgsz": config.image_size, **asdict(config.inference)},
            "policy": policy, "overflow": overflow,
        }
        write_json(folder / "applied_config.json", applied)
        summary["environment"] = environment()
        save_status(folder, summary)

        stage = "preprocessing"
        records, categories = synthetic_data()
        data_dir = folder / "data"
        manifest = preprocess(records, categories, output_dir=data_dir, **applied["split"])
        mapping = ClassMapping.load(data_dir / "class_mapping.json")
        by_id = {record["image_id"]: record for record in records}
        images = [by_id[key] for key in manifest["val"]]
        source = {"synthetic": True, "purpose": "가상 호출 전용, 학습 불가", "images": images}
        data_file = folder / "demo_data.yaml"
        with data_file.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(source, stream, allow_unicode=True)

        stage = "model"
        calls = []

        def constructor(argument):
            calls.append({"constructor": "DemoModel", "argument_name": Path(argument).name})
            return DemoModel(images, overflow)

        model = create_model(config.model, constructors={config.model.family: constructor})
        write_json(folder / "model.json", {
            "requested": applied["model"], "calls": calls, "mock": True,
            "observed_class": type(model).__name__, "match_status": "unverified",
            "weights_loaded": False,
            "checkpoint_sha256": sha256(checkpoint) if checkpoint is not None else None,
        })

        stage = "evaluation"
        evaluation = evaluate_model(model, model_ref=ref, data_yaml=data_file,
                                    image_size=config.image_size, batch_size=config.train.batch_size)
        write_json(folder / "evaluation.json", {
            **asdict(evaluation), "data": data_file.name, "synthetic": True,
            "note": "Mock 고정값이며 실제 성능이 아닙니다.",
        })

        stage = "inference"
        inference = predict(model, model_ref=ref, source="synthetic-val", config=config)
        if inference.sizes != {r["image_id"]: (r["width"], r["height"]) for r in images}:
            raise ValueError("가상 입력과 추론 이미지 정보가 다릅니다.")
        write_json(folder / "inference.json", {**asdict(inference), "synthetic": True})

        stage = "submission"
        limit = inference.settings.max_detections
        summary["postprocess"] = {"policy": policy, "max_detections": limit,
                                  "before": len(inference.predictions)}
        selected = save_submission(folder / "demo_submission.csv", inference.predictions,
                                   mapping=mapping, sizes=inference.sizes,
                                   max_detections=limit, policy=policy)
        summary["postprocess"].update(after=len(selected.kept), removed=selected.removed_count)

        stage = "hashes"
        required = ("applied_config.json", "data/class_mapping.json", "data/manifest.json",
                    "data/validation_report.json", "data/labels.json", "demo_data.yaml",
                    "model.json", "evaluation.json", "inference.json", "demo_submission.csv")
        summary["sha256"] = {name: sha256(folder / name) for name in required}
        stage = "finalize"
        save_status(folder, dict(summary, status="success", ended_at=utc_now()))
    except Exception as exc:
        summary.update(status="failed", ended_at=utc_now(), failed_stage=stage,
                       error={"type": type(exc).__name__, "message": error_message(exc)})
        save_status(folder, summary)
        raise
    return folder
