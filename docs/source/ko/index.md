# zae-engine

<div class="zae-hero"><div>
<p class="zae-tagline">부품처럼 바꿔 끼우는 PyTorch 연구 코드</p>
<p>논문의 모델을 그대로 쓰거나 원하는 블록으로 바꾸세요. 과제에 맞는 학습 스텝만 작성하면 나머지는 Trainer가 맡습니다. 장치가 하나든 여러 개든 같습니다.</p>
<p class="zae-home-actions"><a class="zae-primary" href="getting-started/quickstart.html">첫 실험 실행하기</a> <a href="tutorials/index.html">튜토리얼 보기</a></p>
</div><img class="only-light" src="_static/home.svg" width="640" height="455" alt="특징 맵으로 그린 인코더와 디코더. 블록 하나를 직접 만든 블록으로 바꾼 모습."><img class="only-dark" src="_static/home-dark.svg" width="640" height="455" alt="특징 맵으로 그린 인코더와 디코더. 블록 하나를 직접 만든 블록으로 바꾼 모습."></div>

:::::{container} zae-install
````{only} dev
@VERSION@은 개발 중인 버전으로, 아직 PyPI에 없습니다.

```bash
python -m pip install "zae-engine @ git+https://github.com/zae-park/zae-engine@dev"
```
````

````{only} stable
```bash
python -m pip install "zae-engine==@VERSION@"
```
````

이 문서는 @VERSION@ 버전을 설명합니다. 위쪽 메뉴에서 설치한 버전을 선택하세요. 자세한 내용은 [설치 및 버전 선택](getting-started/install)에 있습니다.
:::::

## 과제마다 클래스 하나

:::::{container} zae-split
::::{container} zae-points
**모델은 자유롭게.** [CNNBase](api/models/CNNBase)는 어떤 [블록](guide/models)으로든 CNN을 만듭니다. 일반 `nn.Module`도 쓸 수 있습니다.

**스텝만 직접.** 손실을 반환하면 [Trainer](guide/trainer)가 데이터 이동, 가중치 갱신, 검증, 로깅을 처리합니다.

**필요한 기능만 추가.** [애드온](guide/addons)으로 혼합 정밀도, 여러 GPU, 체크포인트, 로깅, 안전한 중단을 더합니다.

이 예제는 다운로드 없이 CPU에서 그대로 실행됩니다.
::::

```{literalinclude} /examples/home.py
:language: python
```
:::::

## 과제에서 시작하기

::::{grid} 1 2 3 3
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} 첫 번째 실험
:link: getting-started/quickstart
:link-type: doc
:img-top: /images/quickstart.svg
:img-alt:

Trainer로 분류기를 학습하고 검증합니다.
:::

:::{grid-item-card} 독립 컴포넌트
:link: tutorials/components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Trainer 없이 collator, CNN, 지표를 조합합니다.
:::

:::{grid-item-card} 신호 분류
:link: tutorials/signal-classification
:link-type: doc
:img-top: /images/signal-classification.svg
:img-alt:

1D CNN으로 두 주파수를 구분합니다.
:::

:::{grid-item-card} 분할
:link: tutorials/segmentation
:link-type: doc
:img-top: /images/segmentation.svg
:img-alt:

이미지의 전경을 픽셀 단위로 찾습니다.
:::

:::{grid-item-card} 복원
:link: tutorials/reconstruction
:link-type: doc
:img-top: /images/reconstruction.svg
:img-alt:

AutoEncoder로 노이즈를 제거합니다.
:::

:::{grid-item-card} 조건부 VAE
:link: tutorials/conditional-vae
:link-type: doc
:img-top: /images/conditional-vae.svg
:img-alt:

VAE에 직접 정의한 학습 목표를 적용합니다.
:::
::::

## 구성 요소 찾기

<div class="zae-links">
<a href="api/trainer/index.html"><strong>Trainer</strong><span>학습 루프, 진행 상태, 애드온</span></a>
<a href="api/data/index.html"><strong>데이터</strong><span>데이터셋, collator, 전처리</span></a>
<a href="api/models/index.html"><strong>모델</strong><span>모델 구조, 빌더, 1D·2D·3D 변환</span></a>
<a href="api/objectives/index.html"><strong>손실 함수와 지표</strong><span>학습 목표와 평가</span></a>
<a href="api/components/index.html"><strong>신경망 구성 요소</strong><span>블록, 레이어, 활성화 함수</span></a>
<a href="api/schedulers/index.html"><strong>스케줄러</strong><span>학습률 스케줄</span></a>
<a href="api/operations/index.html"><strong>유틸리티</strong><span>연산과 데코레이터</span></a>
<a href="api/modules/index.html"><strong>전체 모듈</strong><span>Python 패키지 전체</span></a>
</div>

## 더 알아보기

<div class="zae-links">
<a href="guide/index.html"><strong>사용자 가이드</strong><span>구성 요소를 함께 쓰는 방법과 한계</span></a>
<a href="guide/architectures.html"><strong>논문과 다른 점</strong><span>모델을 확인한 기준과 차이점</span></a>
<a href="guide/migration.html"><strong>업그레이드</strong><span>버전별 새 기능과 바꿔야 할 코드</span></a>
<a href="development/index.html"><strong>개발 및 기여</strong><span>버전, 로드맵, 기여 방법</span></a>
</div>

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
