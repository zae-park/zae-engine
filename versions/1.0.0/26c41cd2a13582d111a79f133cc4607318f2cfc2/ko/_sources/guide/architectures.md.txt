# 입출력 형태와 논문 구조

모델의 각 부분이 서로에게 기대하는 것과, 구현이 이름을 따온 논문과 다른 점을 설명합니다. 논문의 결과와 비교하기 전에 읽어 주세요.

## 입출력 형태

| 수준 | 호출 방법 | 반환값 |
| --- | --- | --- |
| Foundation, 예: [resnet18](../api/models/resnet18) | `pretrained` | 논문 설정을 갖춘 완성된 모델 |
| Builder, 예: [CNNBase](../api/models/CNNBase) | 채널 수, `width`, `layers`, 블록 클래스와 옵션 | 모델 |
| Block, 예: [BasicBlock](../api/components/BasicBlock) | `block(ch_in, ch_out, stride=..., groups=..., norm_layer=...)` | 채널 수 `ch_out * expansion`, 해상도는 `stride`로 나눈 값 |
| Layer, 예: [Inv1d](../api/components/Inv1d) | 레이어별 인자 | 각 레이어 참고 |

입력 형태:

| 구성 요소 | 입력 | 출력 |
| --- | --- | --- |
| CNNBase, ResNet | (배치, `ch_in`, 높이, 너비) | (배치, `ch_out`), softmax 없음 |
| AutoEncoder, `unet_brain` | (배치, `ch_in`, 높이, 너비), 크기는 `2 ** len(layers)`의 배수 | sigmoid 또는 `act_layer`를 거친 (배치, `ch_out`, 높이, 너비) |
| NestedUNet | (배치, `in_ch`, 높이, 너비), 크기는 `minimum_resolution`의 배수 | 결과와 디코더 단계별 보조 출력, 모두 sigmoid 없음 |
| `u2net` | (배치, `ch_in`, 높이, 너비), 크기 제한 없음 | 합쳐진 결과와 입력 해상도의 보조 출력 6개, 모두 sigmoid 없음 |
| EncoderBase | (배치, 길이, `d_model`) | 입력과 같은 형태 |
| DecoderBase | target과 memory, 둘 다 (배치, 길이, `d_model`) | target과 같은 형태 |
| SE1d, CBAM1d, Inv1d, SKConv1D | (배치, 채널, 길이) | (배치, 채널, 길이), `stride`를 쓰면 길이가 줄어듦 |
| Inv2d | (배치, 채널, 높이, 너비), 크기는 `stride`의 배수 | (배치, 채널, 높이, 너비), `stride`를 쓰면 크기가 줄어듦 |
| DynOPool1d | (배치, 채널, 길이) | (배치, 채널, 새 길이). 길이를 학습 |
| DynOPool2d | (배치, 채널, 높이, 너비) | (배치, 채널, 새 높이, 새 너비). 둘 다 학습 |

- 인코더와 디코더 레이어는 `layer_factory(d_model=..., nhead=..., dim_feedforward=..., dropout=...)`에 추가 인자를 더해 호출합니다.
- `src_key_padding_mask`는 패딩 위치가 True입니다. Hugging Face 토크나이저의 `attention_mask`와 반대입니다.
- TransformerBase의 임베딩은 직접 만든 모듈입니다. 위치 정보도 그 안에 포함해야 합니다.
- 언어 모델처럼 뒤쪽 위치를 가려야 하는 모델은 마스크를 직접 만들지 말고 EncoderBase에 `is_causal=True`, DecoderBase에 `tgt_is_causal=True`, TransformerBase에 `src_is_causal`이나 `tgt_is_causal`을 전달하세요. 다른 마스크가 없으면 이를 지원하는 GPU에서 PyTorch가 flash attention을 사용할 수 있습니다. 다른 마스크를 함께 전달하면 둘 다 적용됩니다.

## 다른 구현과 비교 확인

아래 모델은 같은 가중치를 넣으면 기준 구현과 같은 출력을 냅니다. 테스트는 무작위 가중치를 사용하며 내려받기가 필요 없습니다.

| 모델 | 기준 구현 |
| --- | --- |
| `resnet18` ~ `resnet152` | torchvision |
| `unet_brain` | mateuszbuda/brain-segmentation-pytorch. 공개된 가중치로도 확인 |
| `bert_base` | Hugging Face transformers의 BertModel |
| 논문 값을 쓴 `seresnet18`, `seresnet50` | SqueezeExcitation을 넣은 torchvision |
| `u2net` | 테스트 안에 작성한 계층 표의 구현 |
| `Inv2d`, 논문 값을 쓴 `Inv1d` | 테스트 안에 풀어 쓴 논문의 수식 |
| `DynOPool1d`, `DynOPool2d` | 테스트 안에 풀어 쓴 논문의 식. 출력, 기울기, GMACs 손실을 비교 |

## 논문과 다른 점

| 구성 요소 | 차이 |
| --- | --- |
| ResNet | torchvision처럼 Bottleneck의 3x3 합성곱에서 stride를 적용("V1.5"). 블록의 합성곱에 bias가 있으며 사전학습 모델에서는 0 |
| BasicBlock의 `groups` | 두 번째 합성곱에만 적용 |
| Bottleneck의 `groups` | 3x3 합성곱의 채널 수가 `ch_out * groups`. ResNeXt의 너비와 다름 |
| AutoEncoder로 만든 U-Net | 합성곱에 패딩과 정규화를 적용해 출력 크기가 입력과 같음 |
| SE-ResNet, CBAM-ResNet | 기본값은 잔차 블록 전체 뒤에 attention을 적용하고 축소 비율이 8. `seresnet50(reduction=16, placement="residual")`은 SE-ResNet 논문과 같음 |
| CBAM1d, CBAM-ResNet | 기본값은 채널 attention에 평균만 사용. 논문은 최댓값도 사용: `max_pool=True`. 저자의 코드는 공간 attention도 정규화: `spatial_norm=True`. `cbamresnet50(reduction=16, placement="residual", max_pool=True, spatial_norm=True)`은 이 코드와 계산이 같음. 초기 가중치는 비교하지 않아 다를 수 있음 |
| 기본값의 NestedUNet | 파라미터가 4400만 개가 아닌 6530만 개이고 채널, dilation, 풀링, 업샘플링, 보조 출력도 다름. 논문의 모델은 [u2net](../api/models/u2net) 사용 |
| TransformerBase | 임베딩에 `d_model`의 제곱근을 곱하지 않음 |
| Inv1d | 기본값은 stride에 평균이 아닌 최대 풀링을 사용하고, ReLU 뒤에 정규화. 논문의 계산: `pool="avg", norm_first=True`. Inv2d는 논문과 같음 |
| RotaryPositionalEncoding | 레이어마다 query와 key를 회전하지 않고 입력을 한 번만 회전 |
| RelativePositionalEncoding | LearnablePositionalEncoding처럼 위치별 학습 벡터를 더함. 토큰 사이의 거리를 표현하지 않음 |
| GumbelSoftMax | 노이즈와 temperature가 없는 straight-through 기울기의 softmax |
