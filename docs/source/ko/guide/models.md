# 모델 아키텍처와 빌더

연구 목적에 따라 서로 다른 추상화 수준에서 모델을 선택할 수 있습니다.

| 수준 | 제어할 항목 | 예제 |
| --- | --- | --- |
| Foundation | 알려진 모델 구조 및 설정 | [resnet18](../api/models/resnet18) |
| Builder | 채널, 폭, 블록 종류, 단계별 깊이 | [CNNBase](../api/models/CNNBase) |
| Block / Layer | 작은 재사용 연산 단위 | [BasicBlock](../api/components/BasicBlock), [Inv1d](../api/components/Inv1d) |

Foundation은 초기 설정을 제공하고, Builder는 모델 전체를 복제하지 않고 구조의 일부를 바꿀 수 있게 합니다. Block과 Layer는 일반적인 torch.nn.Module 코드 안에서도 활용할 수 있습니다.

## 직접 만든 블록 사용하기

CNNBase는 `block(ch_in, ch_out, stride=..., groups=..., norm_layer=...)`로 호출할 수 있는 블록을 모두 받습니다. 블록은 `ch_out * expansion`개의 채널을 반환하고 해상도를 `stride`만큼 줄여야 합니다. `expansion`이 1이 아니면 클래스 속성으로 지정하세요.

`dilation`은 출력 모양과 파라미터 수를 바꾸지 않고 모든 블록의 수용 영역을 넓힙니다. 값이 1이 아닐 때만 블록에 전달되며, 이 인자를 받지 않는 블록에서는 TypeError가 발생합니다.

## AutoEncoder와 U-Net

AutoEncoder도 같은 블록을 사용합니다. `layers`로 단계 수와 단계별 블록 수를 정합니다. 단계마다 해상도가 절반으로 줄어들므로 입력 크기는 `2 ** len(layers)`로 나누어떨어져야 합니다.

`skip_connect=True`이면 디코더의 각 단계가 해상도가 같은 인코더 특징을 함께 받습니다. UNetBlock에서는 U-Net처럼 각 단계 첫 블록의 풀링 전 출력을 사용하고, 다른 블록에서는 그 단계의 입력을 사용합니다. 직접 만든 블록에서 첫 번째 방식을 쓰려면 forward 메서드에 `return_feature` 인자를 추가하고, 이 값이 참일 때 출력과 특징을 함께 반환하세요.

인코더와 디코더 사이의 동작을 바꾸려면 `encode`와 `decode`를 사용합니다.

```python
class Shifted(AutoEncoder):
    def forward(self, x, shift):
        feature, skips = self.encode(x)
        return self.decode(self.bottleneck(feature) + shift, skips)
```

[AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), [TransformerBase](../api/models/TransformerBase)도 구현되어 있습니다. 블록을 변경하기 전에 생성자와 입력/출력 계약을 살펴봅니다. [DimConverter](../api/models/DimConverter)는 구조 변환 도구이며, 다른 차원으로 변환한 가중치 및 출력이 의미적으로 동등하다고 가정하지 않습니다.

[독립 컴포넌트 튜토리얼](../tutorials/components)에서는 Trainer 없이 CPU CNN을 생성합니다.

## 검증된 연구 예제

- [1D CNN 분류](../tutorials/signal-classification): 구조적 차원 변환 및 학습.
- [U-Net 분할](../tutorials/segmentation): 픽셀 단위 확률을 반환하는 Foundation.
- [AutoEncoder 복원](../tutorials/reconstruction): 4단계 Builder와 쌍으로 구성된 정답.
- [조건부 VAE](../tutorials/conditional-vae): 연구자가 정의한 목표와 잠재 텐서 계약.
