# 튜토리얼

모든 예제는 직접 생성한 데이터를 사용하며 CPU에서 바로 실행됩니다. 로그인이나 사전학습 가중치, 외부 데이터셋이 필요하지 않습니다. 사용법을 보여 주는 예제이므로 모델 성능을 평가하는 용도는 아닙니다. [첫 분류 실험](../getting-started/quickstart)부터 시작하세요.

::::{grid} 1 2 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 구성 요소만 따로 쓰기
:link: components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Trainer 없이 collator, CNN, 지표를 함께 씁니다.
:::

:::{grid-item-card} 신호 분류
:link: signal-classification
:link-type: doc
:img-top: /images/signal-classification.svg
:img-alt:

1D CNN으로 두 주파수를 구분합니다.
:::

:::{grid-item-card} 분할
:link: segmentation
:link-type: doc
:img-top: /images/segmentation.svg
:img-alt:

이미지에서 물체의 영역을 픽셀 단위로 찾습니다.
:::

:::{grid-item-card} 복원
:link: reconstruction
:link-type: doc
:img-top: /images/reconstruction.svg
:img-alt:

AutoEncoder로 노이즈를 제거합니다.
:::

:::{grid-item-card} 조건부 VAE
:link: conditional-vae
:link-type: doc
:img-top: /images/conditional-vae.svg
:img-alt:

직접 정의한 손실 함수로 VAE를 학습합니다.
:::

:::{grid-item-card} 확산 모델
:link: diffusion
:link-type: doc
:img-top: /images/diffusion.svg
:img-alt:

두 모델로 노이즈에서 신호를 생성합니다.
:::

:::{grid-item-card} 사전 학습과 증류
:link: representation
:link-type: doc
:img-top: /images/representation.svg
:img-alt:

라벨 없이 학습하고 모델을 작게 만듭니다.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1
components
signal-classification
segmentation
reconstruction
conditional-vae
diffusion
representation
```
