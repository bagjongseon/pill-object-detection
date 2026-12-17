"""합성 데이터 데모의 정상·실패·CLI 실행을 검증한다."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pill_detection.data.class_mapping import ClassMapping
from pill_detection.experiment import sha256
from pill_detection.pipeline import run_demo

ROOT = Path(__file__).parents[1]
DEFAULT = ROOT / "configs/default.yaml"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_demo_artifacts_and_repeatability(tmp_path):
    a, b = [run_demo(DEFAULT, tmp_path, run_id=name) for name in ("one", "two")]
    status = read(a / "run_summary.json")
    assert status["run_id"] == "one" and status["status"] == "success"
    assert status["mode"] == "demo" and status["synthetic"]
    assert status["started_at"] <= status["ended_at"]
    assert status["environment"]["python"]
    assert len(status["sha256"]) == 10
    assert status["sha256"] == read(b / "run_summary.json")["sha256"]
    for name, digest in status["sha256"].items():
        assert sha256(a / name) == digest
    manifest = read(a / "data/manifest.json")
    assert set(manifest["train"] + manifest["val"]) == set(read(a / "data/labels.json"))
    assert read(a / "data/validation_report.json")["excluded"] == 1
    source = yaml.safe_load((a / "demo_data.yaml").read_text(encoding="utf-8"))
    assert source["synthetic"] and [i["image_id"] for i in source["images"]] == manifest["val"]
    model = read(a / "model.json")
    assert model["observed_class"] == "DemoModel" and model["checkpoint_sha256"] is None
    assert model["requested"]["weights"] == "yolo11m.pt"
    evaluation, inference = read(a / "evaluation.json"), read(a / "inference.json")
    assert evaluation["model_ref"] == inference["model_ref"] == "yolo11m.pt"
    assert evaluation["synthetic"] and inference["synthetic"]
    assert evaluation["batch"] == 16 and evaluation["split"] == "val"
    assert evaluation["data"] == "demo_data.yaml" and evaluation["metrics"]["map50_95"] == 0.23
    assert inference["image_size"] == evaluation["imgsz"] == 1280
    assert inference["settings"] == dict(confidence=0.25, max_detections=4, tta=False)
    assert set(inference["sizes"]) == set(manifest["val"])
    mapping = ClassMapping.load(a / "data/class_mapping.json")
    with (a / "demo_submission.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(inference["predictions"]) == 3
    for row, pred in zip(rows, sorted(inference["predictions"], key=lambda p: p["image_id"]), strict=True):
        assert row["image_id"] == pred["image_id"]
        assert int(row["category_id"]) == mapping.to_category(pred["class_id"])
        assert float(row["score"]) == pred["score"]


def test_overflow_and_recovery_in_new_run(tmp_path):
    with pytest.raises(ValueError, match="초과"):
        run_demo(DEFAULT, tmp_path, run_id="bad", overflow=True)
    failed = tmp_path / "bad"
    status = read(failed / "run_summary.json")
    assert status["status"] == "failed" and status["failed_stage"] == "submission"
    assert status["error"]["type"] == "ValueError" and "5건" in status["error"]["message"]
    assert status["ended_at"] and not (failed / "demo_submission.csv").exists()
    ok = run_demo(DEFAULT, tmp_path, policy="top_k", overflow=True)
    assert read(ok / "run_summary.json")["postprocess"] == dict(
        policy="top_k", max_detections=4, before=6, after=5, removed=1)
    assert read(failed / "inference.json") == read(ok / "inference.json")
    assert read(failed / "run_summary.json") == status


def test_missing_artifact_never_success(tmp_path, monkeypatch):
    from pill_detection import pipeline

    def missing(*args, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(kept=(), removed_count=0)

    monkeypatch.setattr(pipeline, "save_submission", missing)
    with pytest.raises(FileNotFoundError):
        run_demo(DEFAULT, tmp_path, run_id="partial")
    status = read(tmp_path / "partial/run_summary.json")
    assert status["failed_stage"] == "hashes" and status["status"] == "failed"


def test_cli(tmp_path):
    def cli(*args):
        return subprocess.run([sys.executable, "-B", ROOT / "main.py", *args],
                              cwd=tmp_path, capture_output=True)

    assert b"--policy" in cli("--help").stdout
    assert cli("--mode", "train").returncode == 2
    base = ("--mode", "demo", "--output-dir", tmp_path, "--run-id", "cli", "--config")
    bad = tmp_path / "bad.yaml"
    bad.write_text("{}", encoding="utf-8")
    assert cli(*base, bad).returncode == 1
    assert cli(*base, DEFAULT).returncode == 0
    assert cli(*base, DEFAULT).returncode == 1


def test_offline_and_import(tmp_path):
    script = """
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "src")]
def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {"torch", "ultralytics"}:
        raise RuntimeError(args[0])
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(event)
sys.addaudithook(guard)
import main
from pill_detection.pipeline import run_demo
assert not list(Path.cwd().iterdir())
run_demo(root / "configs/default.yaml", Path.cwd())
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script, ROOT], cwd=tmp_path, check=True)
