# 레이어, 스케줄러 및 연산

재사용 컴포넌트를 일반 PyTorch 실험에 직접 조합할 수 있습니다.

- [BasicBlock](../api/components/BasicBlock)과 [Bottleneck](../api/components/Bottleneck)은 잔차 블록, [SE1d](../api/components/SE1d) 및 [CBAM1d](../api/components/CBAM1d)는 어텐션 구성 요소입니다.
- [WarmUpScheduler](../api/schedulers/WarmUpScheduler), [CosineAnnealingScheduler](../api/schedulers/CosineAnnealingScheduler), [SchedulerChain](../api/schedulers/SchedulerChain)은 옵티마이저에 적용합니다. total_iters를 갱신 또는 epoch 단위 정책과 맞추고 실제 학습률 시퀀스를 검증합니다.
- [RunLengthCodec](../api/operations/RunLengthCodec)과 [arg_nearest](../api/operations/arg_nearest)는 후처리 및 인덱싱 문제에 활용합니다.

SchedulerChain은 자동 구간 전환 시 첫 학습률을 유지하고 소진 시 마지막 값을 보존합니다. 실험할 때 패키지 버전과 스케줄 설정을 기록하세요.

```{versionchanged} 0.8.0
SchedulerChain이 스케줄을 정확히 따르므로, 이전 실험과 학습률이 다를 수 있습니다.
```
