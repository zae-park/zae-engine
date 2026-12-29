# 튜토리얼

합성 데이터로 CPU에서 실행하며 성능이 아니라 동작 계약을 검증합니다. 인증 정보, 사전학습 가중치, 외부 데이터셋이 필요하지 않습니다. [첫 분류 실험](../getting-started/quickstart)으로 시작하세요.

::::{grid} 1 2 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 독립 컴포넌트
:link: components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Trainer 없이 collator, CNN, 지표를 조합합니다.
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

이미지의 전경을 픽셀 단위로 찾습니다.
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

VAE에 직접 정의한 학습 목표를 적용합니다.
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
```
