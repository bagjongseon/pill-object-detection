# Pill Object Detection — Model Experimentation & Pipeline Reliability

알약 탐지 결과를 평가하고 제출할 때 **잘못된 좌표, 지표 이름, 중복 추론, 검출 개수 초과**를 어떻게 발견하고 처리할까? 이 저장소는 그 과정을 가상 데이터와 Mock 모델로 재현한다.

**자동화 테스트 182개 통과 · 회귀 결함 4건 재현 및 수정 · 독립 데모 2회의 주요 파일 10개 일치**<br>
Windows 11과 CPython 3.13.9의 독립 가상환경에서 설치와 테스트를 확인했다. 실제 모델 학습과 성능 측정은 데모 범위에서 제외했다.

[실행 방법](#quick-start) · [기술 문서](docs/technical_notes.md) · [가상 출력 예시](examples/synthetic_demo/README.md)

## Project Overview

3인 팀 프로젝트의 목표는 한 이미지에서 외형이 비슷한 알약의 종류와 위치를 찾는 것이었다. 팀은 모델을 학습하고 검증 지표와 제출 결과를 비교했다. 프로젝트 종료 후 개인 작업에서는 입력 검사부터 제출까지 같은 설정과 클래스 ID를 유지하고, 실패한 실행도 원인을 추적할 수 있도록 파이프라인을 재구성했다.

## My Role

팀에서 **Model Architect**로 후보 모델 비교와 선정, 베이스라인 구현, 모델 크기 선택 기능을 담당했다. 하이퍼파라미터를 조정하며 모델을 학습하고 성능을 비교했으며, 앙상블 전략 검토와 예측 결과 통합에 참여했다. 최종 제출은 팀 성과다.

## Model Selection

| 후보 | 당시 검토한 판단 근거 | 근거 범위 |
|---|---|---|
| YOLO11 | 제한된 GPU와 개발 기간 안에 공통 인터페이스로 모델 크기를 바꾸기 쉬웠다. | 실제 학습 및 제출 비교 |
| RT-DETR | 유사한 객체의 위치 구분에 기대가 있었으나 연산 부담을 고려했다. | L 기록의 모델 귀속 미확인 |
| Faster R-CNN | 작은 객체 탐지 가능성과 2단계 구조의 실험 비용을 함께 검토했다. | 정성 검토 |
| SSD | 처리 속도와 구현 편의성에 비해 정밀한 위치 구분이 우려됐다. | 정성 검토 |

## Historical Experiments

- **개인 실험**에서 학습 횟수와 학습률을 높인 실행의 검증 지표와 제출 점수가 모두 낮아졌다. 다른 설정도 함께 바뀌어 원인을 한 변수로 좁힐 수 없었다.
- **팀 실험**에서는 YOLO11 크기별 검증 결과와 제출 결과를 비교해 최종 모델을 선택했다. 검증 지표만으로 제출 순위를 예측하기 어려운 사례도 있었다.

> 과거 점수와 이미지는 공개 권한 확인 및 별도 승인 후 추가할 수 있다. 모델 귀속이 불분명한 기록은 비교에서 제외했다.

## Problem Analysis

재분석에서 확인한 **표기 오류**는 `metrics.box.map`에 mAP@75:95라는 이름을 붙인 것이다. 실제 의미는 mAP@50:95다. 메인과 제출 경로가 서로 다른 신뢰도 기준으로 각각 추론한 구조도 확인했다.

**잠재 위험**으로는 이미지 경계 밖의 박스 통과, 학습과 제출에서 따로 만든 클래스 매핑의 불일치, 실행 조건과 결과의 연결 누락이 있었다. 이 위험이 모두 실제 오검출이나 점수 하락으로 이어졌는지는 확인되지 않았다.

## Architecture

`main.py`에서 `pipeline.run_demo`를 호출한다. 평가와 추론은 같은 Mock 모델을 사용하며 각 단계의 결과를 실행 ID별로 기록한다.

```mermaid
flowchart TD
    A["설정 검증"] --> B["가상 입력 검사 · 클래스 매핑 · 분할"]
    B --> C["DemoModel 생성"]
    C --> D["평가 지표 추출"]
    C --> E["추론 후 Prediction 검증"]
    E --> F{"이미지별 상한 검사"}
    F -->|허용 또는 Top-K 선택| G["제출 행 검증 및 CSV 저장"]
    F -->|Strict 초과| H["실패 단계와 사유 기록"]
    D --> I["성공 시 산출물 SHA-256 기록"]
    G --> I
```

## Key Improvements

### 박스의 네 변까지 검사

중심 X가 0.90이고 너비가 0.30이면 오른쪽 끝은 1.05다. 두 성분의 범위 검사만으로는 이 오류를 놓친다. 픽셀 좌표를 검사하고 정규화한 뒤 네 변을 다시 확인한다. 자동으로 좌표를 잘라내지 않고 제외 이유를 기록한다.

![가상 박스의 오른쪽 끝이 1.05로 경계를 넘는 예시](docs/assets/bounds.svg)

### 검출 개수 초과 시 정책 선택

동일한 가상 입력에서 Strict는 오류를 드러내고 Top-K는 제출 상한을 맞춘다. Top-K는 이미지별 점수 순으로 선택하므로 실제 정답 후보도 버릴 수 있다. 중복 객체를 병합하지 않는다.

![가상 예측 6건에 대한 Strict와 Top-K 처리 차이](docs/assets/policies.svg)

| 문제와 개선 목적 | 처리 방식 | 검증 근거 |
|---|---|---|
| 경계 밖 라벨 유입 방지 | 원본과 정규화 좌표를 모두 검사 | [경계 반례](tests/test_data_validation.py) |
| 평가 구간 오해 방지 | map50, map75, map을 각각 mAP@50, mAP@75, mAP@50:95에 연결 | [서로 다른 가상 지표의 출력·저장 검사](tests/test_evaluate.py) |
| 클래스 ID 복원 오류 방지 | 매핑을 저장하고 다시 읽어 양방향 대응 확인 | [매핑 테스트](tests/test_class_mapping.py) |
| 추론 결과 불일치 방지 | 검증한 Prediction을 제출에 재사용 | [Mock predict 호출 1회 검사](tests/test_submission.py) |
| 초과 검출 처리 명시 | Strict 차단 또는 Top-K 선택 | [정책별 파이프라인 결과](tests/test_pipeline.py) |
| 분할과 실행 혼동 방지 | 실행 ID별 설정과 분할 목록인 Manifest 저장 | [분할 검사](tests/test_preprocessing.py) |
| 결과 변경 확인 | 산출물의 SHA-256 대조 | [실험 관리 테스트](tests/test_experiment.py) 및 독립 실행 비교 |
| 기존 검사에서 놓친 오류 방지 | 실패 사례를 회귀 테스트로 고정 | [수정 전후 4건](docs/technical_notes.md) |

## Verification

개인 프로젝트 최종 검토 당시 기존 178개 테스트가 통과한 상태에서 네 결함을 발견했다.

```mermaid
flowchart LR
    A["기존 178개 통과"] --> B["신규 4개 실패"]
    B --> C["코드 수정"]
    C --> D["회귀 4개 통과"]
    D --> E["전체 182개 통과"]
```

- 자동화 테스트 실패 0개. 테스트 개수는 코드 커버리지나 탐지 정확도를 나타내지 않는다.
- 동일 조건의 독립 가상 실행에서 요약 파일을 제외한 주요 파일 10개의 지문이 일치했다.
- 기본 Strict는 3건을 저장했다. 초과 Strict는 제출을 차단했고 초과 Top-K는 6건 중 5건을 저장했다.
- wheel 빌드와 wheel에서 직접 불러온 가상 데모 실행에 성공했다. CLI와 설정 파일은 저장소 루트에서 사용한다.

## Quick Start

Windows PowerShell에서 Python 3.10 이상을 사용한다. 아래 명령은 저장소 루트 기준이다. [설치 및 실행 검증 기록](docs/verification.md)은 Windows 11과 CPython 3.13.9에 한정한다. 다른 운영체제와 Python 버전은 검증하지 않았다. 데모에는 실제 가중치나 GPU가 필요하지 않다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
```

다음 명령은 실행마다 고유 ID를 자동 생성한다. 실행 결과는 `runs/<실행 ID>/run_summary.json`에서 확인한다.

```powershell
# 정상 Strict — CSV 저장, 종료 코드 0
.\.venv\Scripts\python.exe main.py --mode demo --config configs/default.yaml --output-dir runs --policy strict

# 초과 Strict — 의도한 실패, CSV 미생성, 종료 코드 1
.\.venv\Scripts\python.exe main.py --mode demo --config configs/default.yaml --output-dir runs --policy strict --overflow

# 초과 Top-K — 6건 중 5건 저장, 종료 코드 0
.\.venv\Scripts\python.exe main.py --mode demo --config configs/default.yaml --output-dir runs --policy top_k --overflow
```

## Project Structure

```text
.
├── README.md
├── .gitignore
├── main.py
├── pyproject.toml
├── configs/default.yaml
├── src/pill_detection/       설정, 모델, 평가, 추론, 제출, 실행 관리
│   └── data/                 검증, 매핑, 전처리
├── tests/                    단위·통합 테스트
├── docs/
│   ├── assets/               가상 사례 도식
│   ├── technical_notes.md
│   └── verification.md
└── examples/synthetic_demo/  가상 출력 예시
```

## Limitations

원본 데이터셋과 학습 가중치를 보유하고 있지 않다. 실제 YOLO11 및 RT-DETR 실행 호환성, 학습과 추론 성능, 공식 대회 제출 규격, 실제 학습 재현성은 검증하지 않았다. 검증 범위는 가상 데이터 처리와 소프트웨어 동작이다.

## Credits & AI Usage

기존 모델 실험은 3인 팀 프로젝트에서 수행했다. 이 저장소는 프로젝트 종료 후 개인적으로 재구성한 결과다. 개인 개선 과정에서 ChatGPT와 Codex를 코드 분석, 설계, 구현, 테스트 및 문서화에 활용했다.
