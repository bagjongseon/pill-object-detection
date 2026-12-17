"""로컬 데모 실행의 상태와 파일 동일성을 기록한다."""

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def create_run(output_dir, run_id=None):
    if run_id is None:
        run_id = "demo_" + uuid4().hex
    if (not isinstance(run_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", run_id, re.I)):
        raise ValueError("run_id는 영문·숫자로 시작하는 1~80자의 영문, 숫자, _, -만 허용합니다. 예약명은 제외합니다.")
    folder = Path(output_dir) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment():
    packages = {}
    for name in ("PyYAML", "pytest", "numpy", "torch", "ultralytics"):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        packages[name] = {"installed": version is not None, "version": version}
    return {"python": platform.python_version(), "os": platform.system(),
            "release": platform.release(), "packages": packages}


def write_json(path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


def save_status(folder, status):
    # 현재 실행의 상태 파일만 교체한다. 다른 산출물은 덮어쓰지 않는다.
    temp = folder / (uuid4().hex + ".tmp")
    write_json(temp, status)
    temp.replace(folder / "run_summary.json")


def error_message(exc):
    # 외부 예외의 원문에는 로컬 경로나 인증 정보가 포함될 수 있다.
    if isinstance(exc, FileExistsError):
        return "이미 존재하는 실행 ID 또는 파일입니다."
    if isinstance(exc, FileNotFoundError):
        return "필수 입력 파일을 찾을 수 없습니다."
    if isinstance(exc, OSError):
        return "파일을 읽거나 저장할 수 없습니다."
    if isinstance(exc, ValueError) and re.fullmatch(
        r"demo_\d+: 탐지 \d+건, 최대 \d+건 초과", str(exc)
    ):
        return str(exc)
    return "입력값 또는 단계별 실행 조건을 확인하세요."
