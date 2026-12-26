# 모델 아키텍처와 빌더

연구 목적에 따라 서로 다른 추상화 수준에서 모델을 선택할 수 있습니다.

| 수준 | 제어할 항목 | 예제 |
| --- | --- | --- |
| Foundation | 알려진 모델 구조 및 설정 | [resnet18](../api/models/resnet18) |
| Builder | 채널, 폭, 블록 종류, 단계별 깊이 | [CNNBase](../api/models/CNNBase) |
| Block / Layer | 작은 재사용 연산 단위 | [BasicBlock](../api/components/BasicBlock), [Inv1d](../api/components/Inv1d) |

Foundation은 초기 설정을 제공하고, Builder는 모델 전체를 복제하지 않고 구조의 일부를 바꿀 수 있게 합니다. Block과 Layer는 일반적인 torch.nn.Module 코드 안에서도 활용할 수 있습니다.

[AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), [TransformerBase](../api/models/TransformerBase)도 구현되어 있습니다. 블록을 변경하기 전에 생성자와 입력/출력 계약을 살펴봅니다. [DimConverter](../api/models/DimConverter)는 구조 변환 도구이며, 다른 차원으로 변환한 가중치 및 출력이 의미적으로 동등하다고 가정하지 않습니다.

[독립 컴포넌트 튜토리얼](../tutorials/components)에서는 Trainer 없이 CPU CNN을 생성합니다.

## 검증된 연구 예제

- [1D CNN 분류](../tutorials/signal-classification): 구조적 차원 변환 및 학습.
- [U-Net 분할](../tutorials/segmentation): 픽셀 단위 확률을 반환하는 Foundation.
- [AutoEncoder 복원](../tutorials/reconstruction): 4단계 Builder와 쌍으로 구성된 정답.
- [조건부 VAE](../tutorials/conditional-vae): 연구자가 정의한 목표와 잠재 텐서 계약.
