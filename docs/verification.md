# 독립 가상환경 실행 검증

[README로 돌아가기](../README.md)

Windows 11 x64와 독립 설치한 CPython 3.13.9에서 공개 후보의 설치, 테스트, CLI와 wheel을 확인했다. Anaconda와 시스템 패키지를 공유하지 않았다. 사용자 사이트와 외부 PYTHONPATH는 사용하지 않았고, 편집 가능 설치 후 pill_detection의 로드 위치가 이 저장소의 src/pill_detection인지 확인했다.

## 환경 구성

PowerShell에서 저장소 루트를 기준으로 실행한다. 아래 python은 독립 설치한 CPython을 가리킨다. 검증 시에는 해당 실행 파일을 직접 지정했다. 설치 전의 빈 환경을 확인하기 위해 pip 설치를 분리했다.

```powershell
python -B -m venv --without-pip .venv
.\.venv\Scripts\python.exe -m ensurepip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pip check
```

pip 25.2, pill-detection 0.1.0, PyYAML 6.0.5, pytest 9.2.0, NumPy 2.5.5로 확인했다. 간접 의존성은 colorama 0.4.6, iniconfig 2.3.1, packaging 26.4, pluggy 1.7.0, Pygments 2.21.0이었다. pip check에서 의존성 문제가 없었다. PyTorch와 Ultralytics는 설치하지 않았다. 이 버전 목록은 검증 당시 환경이며 의존성 잠금 파일은 아니다.

## 테스트

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --disable-plugin-autoload
```

| 실행 | 수집 | 통과 | 실패 | 건너뜀 | 오류 | pytest 표시 시간 |
|---|---:|---:|---:|---:|---:|---:|
| README 기본 | 182 | 182 | 0 | 0 | 0 | 3.06초 |
| 캐시 및 외부 플러그인 자동 로딩 비활성화 | 182 | 182 | 0 | 0 | 0 | 2.83초 |

동일한 테스트 모음을 두 번 실행했다. 실행 시간은 해당 환경에서 관측한 값이다.

## CLI와 결과 파일

[Quick Start](../README.md#quick-start)의 세 명령을 각각 새 실행 ID로 실행하고 기본 Strict를 한 번 더 실행했다. 종료 코드와 run_summary.json, CSV 존재 여부 및 데이터 행 수를 대조했다.

| 조건 | 종료 코드 | 상태 | 결과 |
|---|---:|---|---|
| 기본 Strict 두 번 | 0 | success | 각각 3건 저장 |
| 초과 Strict | 1 | failed | demo_3의 후보 5건이 상한 4건을 넘어 submission 단계에서 중단, CSV 없음 |
| 초과 Top-K | 0 | success | 전체 6건 중 1건 제거, 5건 저장 |

초과 두 실행의 inference.json은 바이트 단위로 같았다. 정상 두 실행은 동일한 합성 입력과 설정을 사용했다. 각 성공 실행에서 저장된 SHA-256과 재계산한 지문 10개를 대조했다. 정상 두 실행 간에는 아래 파일의 바이트와 지문이 모두 같았다.

- 설정과 모델 — applied_config.json, model.json
- 데이터 — data/class_mapping.json, data/manifest.json, data/validation_report.json, data/labels.json, demo_data.yaml
- 결과 — evaluation.json, inference.json, demo_submission.csv

ID와 시각이 포함된 run_summary.json은 비교에서 제외했다. 이 검사는 가상 처리 결과의 동일성만 확인한다.

## wheel 빌드와 실행

```powershell
.\.venv\Scripts\python.exe -m pip wheel --disable-pip-version-check --no-cache-dir --no-deps -w dist .
```

생성된 pill_detection-0.1.0-py3-none-any.whl에 pill_detection.data를 포함한 Python 파일 13개가 소스와 바이트 단위로 일치했다. 메타데이터에서 Python 3.10 이상, 필수 PyYAML과 test 및 model 선택 의존성을 확인했다.

별도 임시 작업 폴더에서 가상환경의 Python을 격리 모드로 시작하고 src를 검색 경로에서 제외한 뒤 wheel을 직접 불러왔다. 모듈 13개의 로드 위치를 확인했고 외부 설정 파일을 전달한 run_demo가 성공해 3건을 저장했다. 이 과정은 기존 가상환경의 의존성을 사용했다. 별도 환경에서 wheel을 새로 설치하는 검사는 수행하지 않았다. main.py와 기본 YAML은 저장소에서 제공한다.

## 검증 범위

다른 운영체제 및 Python 버전, 실제 모델과 GPU, 공식 제출 규격, 학습 재현성, GitHub 렌더링은 검증하지 않았다. 테스트 수는 코드 커버리지나 탐지 정확도를 뜻하지 않는다.
