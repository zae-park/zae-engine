# 확산 모델

확산 모델은 데이터에서 노이즈를 제거하는 방법을 배우고, 노이즈에서 새 데이터를 생성합니다. [zae_engine.diffusion](../api/diffusion/NoiseScheduler)은 이 방법을 바꿔 끼울 수 있는 부분으로 나눕니다.

| 부분 | 역할 |
| --- | --- |
| [NoiseScheduler](../api/diffusion/NoiseScheduler) | 타임스텝마다 노이즈의 양을 정함. `linear` 또는 `cosine` |
| [ForwardDiffusion](../api/diffusion/ForwardDiffusion) | 샘플에 노이즈를 추가. [CollateBase](../api/data/CollateBase)에 넣어 쓰는 함수 |
| 모델 | `(x_t, t)`를 받아 노이즈를 반환. [DDPM](../api/diffusion/DDPM)은 U-Net이며, 다른 모듈도 사용 가능 |
| [DDPMTrainer](../api/diffusion/DDPMTrainer) | 노이즈를 예측하도록 모델을 학습 |
| [sample](../api/diffusion/sample) | DDPM이나 DDIM으로 데이터를 생성 |

예제는 같은 데이터와 방법으로 두 모델을 학습합니다. 하나는 1D로 변환한 U-Net이고, 다른 하나는 직접 만든 작은 네트워크입니다. 신호의 형태는 (B, 1, 32)이며, (B, C, H, W) 형태의 이미지도 같은 방법으로 학습할 수 있습니다.

```{literalinclude} /examples/diffusion.py
:language: python
```

`python diffusion.py`로 실행하세요. 데이터에는 주파수가 하나만 있습니다. 예제는 생성한 신호에도 그 주파수가 있는지 확인하지만, 다른 모델만큼 좋은 결과인지는 확인하지 않습니다.

- 학습에는 타임스텝 100개를, 샘플링에는 10단계를 사용합니다. DDPM은 모든 타임스텝을 거치므로 `steps`를 쓰려면 `ddim=True`가 필요합니다.
- `cosine` 스케줄에서 단계 수를 줄이면 `clip`에 데이터의 최대 절댓값을 지정하세요. 예: `sample(..., clip=1.0)`. 지정하지 않으면 모델의 작은 오차가 끝없이 커집니다. 이런 경우에는 경고가 표시됩니다.
- 데이터의 범위를 -1~1 정도로 맞추세요. 샘플링은 표준편차가 1인 노이즈에서 시작합니다.
- 다른 손실로 학습하려면 DDPMTrainer를 상속해 `train_step`을 바꾸세요.

```{versionadded} 0.10.0
이전에는 이 클래스들이 `zae_engine.examples.ddpm_mnist` 예제에 있었고 이미지만 받았습니다. 그 위치에서 import해도 계속 동작합니다.
```
