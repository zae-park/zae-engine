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

`skip_connect=True`이면 디코더의 각 단계가 해상도가 같은 인코더 특징을 함께 받습니다. UNetBlock에서는 U-Net처럼 각 단계 첫 블록의 풀링 전 출력을 사용하고, 다른 블록에서는 그 단계의 입력을 사용합니다. 직접 만든 블록에 `relu2`라는 층이 있으면 첫 번째 방식을 쓰며, 이 층은 다운샘플링보다 앞에 있어야 합니다. 없으면 두 번째 방식을 씁니다.

출력에는 sigmoid가 적용됩니다. 다른 활성화 함수는 `act_layer`로 지정합니다. logits, 노이즈, 범위 제한이 없는 신호에는 `nn.Identity`를, 클래스 확률에는 `functools.partial(nn.Softmax, dim=1)`을 사용합니다. VAE에도 같은 옵션이 있습니다.

인코더와 디코더 사이의 동작을 바꾸려면 `encode`와 `decode`를 사용합니다.

```python
class Shifted(AutoEncoder):
    def forward(self, x, shift):
        feature, skips = self.encode(x)
        return self.decode(self.bottleneck(feature) + shift, skips)
```

[AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), [TransformerBase](../api/models/TransformerBase)도 구현되어 있습니다. 입력과 출력의 형태, 논문과 다른 점은 [입출력 형태와 논문 구조](architectures.md)에 있습니다.

[독립 컴포넌트 튜토리얼](../tutorials/components)에서는 Trainer 없이 CPU CNN을 생성합니다.

## 논문을 따르는 옵션

저장된 가중치를 계속 쓸 수 있도록 기존 모델의 기본값은 바꾸지 않았습니다. 논문 구조는 명시적으로 선택합니다.

```python
from zae_engine.models.foundations import seresnet50, u2net

model = seresnet50(reduction=16, placement="residual")  # shortcut을 더하기 전에 attention 적용
result, *sides = u2net()(images)  # 합쳐진 출력과 보조 출력 6개의 logits
```

- `cbamresnet18`부터 `cbamresnet152`, `se_injection`, `cbam_injection`에도 같은 옵션이 있습니다. CBAM에는 논문의 채널 attention을 위한 `max_pool`과 저자 코드의 정규화를 위한 `spatial_norm`도 있습니다. 한 위치에서 저장한 가중치는 다른 위치의 모델에 불러올 수 없습니다.
- 직접 만든 모델에서는 BasicBlock이나 Bottleneck의 `block.attention`에 원하는 모듈을 대입합니다. shortcut을 더하기 전에 적용됩니다.
- `u2net`은 출력 7개 모두에 대한 `binary_cross_entropy_with_logits`의 합으로 학습합니다. 사전학습 가중치는 없습니다.

```{versionadded} 0.9.0
`act_layer`, `reduction`, `placement`, `max_pool`, `spatial_norm`, `u2net`.
```

## 특징 맵의 크기 학습하기

[DynOPool2d](../api/components/DynOPool2d)는 풀링 레이어를 대신하며 출력의 높이와 너비를 학습합니다. 신호에는 [DynOPool1d](../api/components/DynOPool1d)을 사용하세요. 제한이 없으면 크기가 계속 커질 수 있어서 논문은 연산량을 손실에 더합니다.

```python
from zae_engine.nn_night import DynOPool2d

first, second = DynOPool2d(), DynOPool2d()  # both start with half the size
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), first,
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), second,
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10),
)
sizes = [first.alpha, second.alpha]
weights = [p for name, p in model.named_parameters() if not name.endswith("alpha")]
optimizer = torch.optim.SGD([{"params": weights}, {"params": sizes, "lr": 0.01}], lr=0.1)

loss = nn.functional.cross_entropy(model(images), labels)
# 뒤따르는 합성곱의 곱셈 수: 커널 크기 * 입력 채널 * 출력 채널 * 위치 수
gmacs = (3 * 3 * 16 * 32 * first.positions() + 3 * 3 * 32 * 64 * second.positions()) / 1e9
loss = loss + 0.1 * gmacs
```

- 가중치를 갱신할 때마다 출력 크기가 바뀔 수 있습니다. 뒤에는 합성곱이나 전역 풀링처럼 크기에 제한이 없는 레이어를 사용하세요.
- `alpha`의 학습률은 가중치보다 낮게 설정하세요. 값이 양수가 아니게 되면 오류가 발생합니다.
- stride가 있는 합성곱을 바꾸려면 stride가 없는 합성곱, 활성화 함수, DynOPool2d 순서로 배치하세요. 나중에 더해지는 분기들은 DynOPool2d 하나를 함께 써야 합니다.
- `print(model)`로 현재 비율을 확인할 수 있습니다.

```{versionadded} 0.10.0
DynOPool1d와 DynOPool2d.
```

```{versionremoved} 1.0.0
DynOPool1d의 이전 이름인 DynOPool. [마이그레이션 안내](migration.md)를 참고하세요.
```

## 1D, 2D, 3D 사이의 변환

[DimConverter](../api/models/DimConverter)는 레이어의 공간 차원 수를 바꾼 모델 사본을 반환합니다. 어떤 가중치를 쓰더라도 변환된 모델은 원본과 동등하지 않습니다. 새 문제에 맞게 검증하거나 학습하세요.

```python
from zae_engine.models.converter import DimConverter
from zae_engine.models.foundations import resnet18

converter = DimConverter(resnet18())
new = converter.convert("2d -> 1d")                    # 구조만 변환
derived = converter.convert("2d -> 1d", weights="sum")  # 2D 커널에서 만든 가중치
```

| weights | 방향 | 변환된 레이어의 커널 |
| --- | --- | --- |
| None (기본값) | 양쪽 | 새로운 무작위 가중치 |
| "sum" | 차원 축소 | 제거되는 축을 따라 합산 |
| "inflate" | 차원 확장 | 새 축을 따라 반복하고 그 크기로 나눔 |
| "center" | 양쪽 | 제거되는 축의 가운데 값, 또는 새 축의 가운데만 채우고 나머지는 0 |
| 함수 | 양쪽 | `policy(weight, shape)`가 새 형태의 텐서를 반환 |

- 가중치 정책을 쓰면 bias와 정규화 값도 복사합니다. Linear처럼 변환이 필요 없는 레이어는 항상 가중치를 유지합니다.
- 변환 여부는 입력이 아니라 레이어의 종류로 정합니다. 그래서 Linear 뒤의 BatchNorm1d는 `2d -> 1d`에서는 그대로지만, `1d -> 2d`에서는 BatchNorm2d로 바뀌어 실행할 때 실패합니다. 이런 레이어는 변환한 뒤에 되돌리세요.
- `forward` 안의 연산은 바뀌지 않습니다. `u2net`과 `original=True`인 NestedUNet은 특징 맵을 bilinear 보간으로 키우므로 1d에서는 실행할 수 없습니다.
- `axis`는 제거하거나 추가할 공간 축입니다. 기본값은 마지막 축입니다. 높이와 너비 앞에 시간 축을 추가하려면 `axis=0`을 사용합니다.
- 차원 수에 의존하지만 변환할 수 없는 레이어는 그대로 둡니다. 경고로 이름을 알리고 이유는 `converter.unsupported`에 남깁니다. `strict=True`를 쓰면 오류가 발생합니다.
- `x.mean((2, 3))`처럼 `forward` 안에 있는 연산은 감지할 수 없습니다. 변환한 모델을 한 번 실행해 보세요.
- 옵티마이저는 변환 후에 생성합니다.

```{versionchanged} 0.9.0
가중치 정책, `axis`, `strict`, 경고를 추가했습니다. bias가 없는 합성곱은 변환 후에도 bias가 없고, `1d -> 3d`와 `3d -> 1d`는 두 단계를 모두 변환하며, 패턴의 첫 번째 차원에 속한 레이어만 바뀝니다. 이전에는 변환된 CNNBase에 `stem.0.bias`가 추가됐습니다. 그런 체크포인트를 불러오려면 먼저 `model.stem[0].bias = torch.nn.Parameter(torch.zeros(model.stem[0].out_channels))`를 실행하세요.
```

## 검증된 연구 예제

- [1D CNN 분류](../tutorials/signal-classification): 구조적 차원 변환 및 학습.
- [U-Net 분할](../tutorials/segmentation): 픽셀 단위 확률을 반환하는 Foundation.
- [AutoEncoder 복원](../tutorials/reconstruction): 4단계 Builder와 쌍으로 구성된 정답.
- [조건부 VAE](../tutorials/conditional-vae): 연구자가 정의한 목표와 잠재 텐서의 형태.
