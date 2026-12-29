# 사용자 가이드

연구 문제에 필요한 구성 요소를 선택합니다. 학습 루프, 데이터 처리, 모델 구성은 서로 독립적인 관심사이며 일반적인 PyTorch 텐서와 모듈을 사용합니다.

## 학습

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Trainer
:link: trainer
:link-type: doc

과제에 맞는 스텝 작성법과 진행 상태, 스케줄링을 설명합니다.
:::

:::{grid-item-card} Add-ons
:link: addons
:link-type: doc

체크포인트, 혼합 정밀도, 여러 GPU, 로깅과 직접 만드는 방법입니다.
:::
::::

## 모델 만들기

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 모델 아키텍처와 빌더
:link: models
:link-type: doc

완성된 모델, 빌더, 직접 만든 블록, 차원 변환을 다룹니다.
:::

:::{grid-item-card} 구성 요소의 계약과 논문 구조
:link: architectures
:link-type: doc

입출력 형태, 다른 구현과의 비교, 논문과 다른 점을 정리합니다.
:::

:::{grid-item-card} 레이어, 스케줄러 및 연산
:link: components
:link-type: doc

코드에 바로 넣어 쓰는 작은 부품입니다.
:::
::::

## 데이터와 평가

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 데이터와 전처리
:link: data
:link-type: doc

collator와 라벨의 형태를 설명합니다.
:::

:::{grid-item-card} 손실 함수와 평가 지표
:link: objectives
:link-type: doc

과제에 맞는 함수를 고릅니다.
:::
::::

## 버전 바꾸기

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 업그레이드
:link: migration
:link-type: doc

버전별 새 기능과 바꿔야 할 코드입니다.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1
trainer
addons
migration
models
architectures
data
objectives
components
```
