# 가상 데이터 출력 예시

모든 ID, 좌표와 신뢰도는 Mock 데모에서 만든 합성 값이다. 실제 알약이나 대회 제출 결과를 나타내지 않는다. 기본 Strict 실행에서 읽을 수 있는 세 파일의 이름만 바꿨다.

- [분할 목록](example_manifest.json) — 유효 8건을 학습용 6건과 검증용 2건으로 분리했다. 실제 학습은 수행하지 않는다.
- [검증 보고서](example_validation_report.json) — 입력 9건 중 시작 좌표가 음수인 1건을 제외했다.
- [출력 CSV](example_submission.csv) — 검증 이미지 2장에 대한 가상 예측 3건이다. 초과 시나리오와 구분한다.

[실행 방법](../../README.md#quick-start)
