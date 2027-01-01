# 손실 함수와 평가 지표

손실 함수는 모델 파라미터 최적화에 사용하고, 평가 지표는 예측 품질을 설명합니다. 평가 지표는 반드시 미분 가능할 필요가 없으며 손실값이 연구 성능을 가장 잘 나타내는 지표인 것도 아닙니다.

- 분류: 문제에 맞는 미분 가능한 손실을 사용하고 예측 라벨에 [accuracy](../api/objectives/accuracy) 또는 [f_beta](../api/objectives/f_beta)를 적용합니다.
- 세그멘테이션: 라벨은 [miou](../api/objectives/miou)로 평가합니다. 샘플의 예측이나 정답에 나타난 클래스를 0번까지 포함해 평균합니다. 학습에는 확률을 입력받는 [soft_miou](../api/objectives/soft_miou)를 사용합니다.
- 구간: 학습에는 [GIoU](../api/objectives/GIoU)를 사용합니다. 시작과 끝의 쌍을 전달하며, 끝이 마지막 샘플의 인덱스라면 1을 더합니다. IoU 손실은 겹치지 않는 구간에서 기울기가 없습니다.
- 라벨 없는 학습 또는 다른 모델을 이용한 학습: [nt_xent](../api/objectives/nt_xent)나 [distillation](../api/objectives/distillation)으로 학습합니다. [튜토리얼](../tutorials/representation.md)을 참고하세요.
- 신호 및 복원: [rms](../api/objectives/rms), [signal_to_noise](../api/objectives/signal_to_noise), [mse](../api/objectives/mse)의 연산 축과 단위를 확인합니다. `metrics.mse`는 float을, `loss.mse`는 기울기가 있는 텐서를 반환합니다.

이 함수들은 Trainer와 독립적입니다. 배치 크기가 다를 때 배치별 평균을 단순 평균하는 것을 피하세요. 전체 데이터 평가에서는 필요한 예측과 정답 또는 카운트를 누적한 후 집계합니다.

```{versionchanged} 0.9.0
`miou`, `f_beta`, `GIoU` 등의 계산을 바로잡아 이전 버전과 결과가 다릅니다. 점수를 비교하기 전에 [업그레이드](migration.md)를 확인하세요.
```
