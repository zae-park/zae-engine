# 손실 함수와 평가 지표

손실 함수는 모델 파라미터 최적화에 사용하고, 평가 지표는 예측 품질을 설명합니다. 평가 지표는 반드시 미분 가능할 필요가 없으며 손실값이 연구 성능을 가장 잘 나타내는 지표인 것도 아닙니다.

- 분류: 문제에 맞는 미분 가능한 손실을 사용하고 예측 라벨에 [accuracy](../api/objectives/accuracy) 또는 [f_beta](../api/objectives/f_beta)를 적용합니다.
- 세그멘테이션: [miou](../api/objectives/miou)의 입력 라벨과 빈 클래스 처리 방식을 확인합니다.
- 신호 및 복원: [rms](../api/objectives/rms), [signal_to_noise](../api/objectives/signal_to_noise), [mse](../api/objectives/mse)의 연산 축과 단위를 확인합니다.

이 함수들은 Trainer와 독립적입니다. 배치 크기가 다를 때 배치별 평균을 단순 평균하는 것을 피하세요. 전체 데이터 평가에서는 필요한 예측과 정답 또는 카운트를 누적한 후 집계합니다.
