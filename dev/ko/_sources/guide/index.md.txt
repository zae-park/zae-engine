# 사용자 가이드

필요한 부분만 골라 읽어도 됩니다. 학습 루프, 데이터 처리, 모델은 따로 쓸 수 있고, 모두 일반적인 PyTorch 텐서와 모듈로 동작합니다.

## 학습

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Trainer
:link: trainer
:link-type: doc

학습 스텝 작성법, 진행 상태, 학습률 스케줄링을 설명합니다.
:::

:::{grid-item-card} Add-ons
:link: addons
:link-type: doc

체크포인트, 혼합 정밀도, 다중 GPU, 로깅과 Add-on을 직접 만드는 방법을 설명합니다.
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

:::{grid-item-card} 입출력 형태와 논문 구조
:link: architectures
:link-type: doc

모델별 입출력 형태와 논문과 다른 점을 정리합니다.
:::

:::{grid-item-card} 레이어, 스케줄러 및 연산
:link: components
:link-type: doc

코드에 바로 가져다 쓸 수 있는 작은 기능을 소개합니다.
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

문제에 맞는 함수를 고르는 방법을 안내합니다.
:::
::::

## 배포

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} ONNX로 내보내기
:link: deployment
:link-type: doc

학습한 모델을 PyTorch 없이 실행하고 결과를 비교하는 방법을 설명합니다.
:::
::::

## 버전 올리기

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 업그레이드
:link: migration
:link-type: doc

버전별 새 기능과 수정할 코드를 정리합니다.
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
deployment
```
