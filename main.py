"""저장소 루트에서 실행하는 합성 데이터 데모."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="가상 데이터와 Mock 모델 전용 데모 (실제 학습 없음)")
    parser.add_argument("--mode", choices=["demo"], required=True, help="가상 실행 모드")
    parser.add_argument("--config", type=Path, required=True, help="설정 YAML")
    parser.add_argument("--output-dir", type=Path, required=True, help="실행 폴더의 상위 경로")
    parser.add_argument("--run-id", help="미지정 시 고유 ID 자동 생성")
    parser.add_argument("--policy", choices=["strict", "top_k"], default="strict",
                        help="이미지별 개수 제한 정책")
    parser.add_argument("--overflow", action="store_true", help="첫 이미지에 가상 후보 5개 배치")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from pill_detection.experiment import error_message
    from pill_detection.pipeline import run_demo

    print("[DEMO] 가상 데이터와 Mock 모델을 사용합니다. 실제 성능 측정이 아닙니다.")
    try:
        folder = run_demo(args.config, args.output_dir, run_id=args.run_id,
                          policy=args.policy, overflow=args.overflow)
    except Exception as exc:
        print(f"데모 실패 ({type(exc).__name__}) {error_message(exc)}", file=sys.stderr)
        return 1
    print(f"데모 완료 {folder.name}/run_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
