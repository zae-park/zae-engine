# zae-engine

<div class="zae-hero"><div>
<p class="zae-tagline">PyTorch 연구를 위한 학습 프레임워크</p>
<p>학습 스텝만 작성하면 반복 학습과 검증, 로깅은 Trainer가 처리합니다. 혼합 정밀도와 다중 GPU는 Add-on으로 더하고, 논문에 나온 모델과 블록도 바로 가져다 쓸 수 있습니다.</p>
<p class="zae-home-actions"><a class="zae-primary" href="getting-started/quickstart.html">첫 실험 시작하기</a> <a href="tutorials/index.html">튜토리얼 보기</a></p>
</div><img class="only-light" src="_static/home.svg" width="640" height="455" alt="특징 맵으로 그린 인코더와 디코더. 블록 하나를 직접 만든 블록으로 바꾼 모습."><img class="only-dark" src="_static/home-dark.svg" width="640" height="455" alt="특징 맵으로 그린 인코더와 디코더. 블록 하나를 직접 만든 블록으로 바꾼 모습."></div>

:::::{container} zae-install
````{only} dev
@VERSION@은 개발 중이라 아직 PyPI에 없습니다. GitHub에서 설치하세요.

```bash
python -m pip install "zae-engine @ git+https://github.com/zae-park/zae-engine@dev"
```
````

````{only} stable
```bash
python -m pip install "zae-engine==@VERSION@"
```
````

이 문서는 @VERSION@ 버전 기준입니다. 다른 버전을 설치했다면 위쪽 메뉴에서 바꾸세요. 자세한 내용은 [설치 및 버전 선택](getting-started/install)을 참고하세요. Python 3.11 또는 3.12와 PyTorch 2.13 이상이 필요합니다.
:::::

## 학습 코드는 이만큼이면 됩니다

:::::{container} zae-split
::::{container} zae-points
**모델 고르기** [CNNBase](api/models/CNNBase)에 원하는 [블록](guide/models)을 넣어 CNN을 만듭니다. 직접 만든 `nn.Module`도 그대로 쓸 수 있습니다.

**학습 스텝 작성하기** 배치 하나로 손실을 계산해 반환합니다. 가중치 갱신과 검증, 로깅은 [Trainer](guide/trainer)가 처리합니다.

**필요한 기능 더하기** 혼합 정밀도, 다중 GPU 학습, 체크포인트 저장 같은 기능은 [Add-on](guide/addons)으로 추가합니다.

데이터를 내려받을 필요 없이 CPU에서 바로 실행해 볼 수 있습니다.
::::

```{literalinclude} /examples/home.py
:language: python
```
:::::

## 예제로 배우기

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

:::{grid-item-card} 구성 요소만 따로 쓰기
:link: tutorials/components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Trainer 없이 collator, CNN, 지표를 함께 씁니다.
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

이미지에서 물체의 영역을 픽셀 단위로 찾습니다.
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

직접 정의한 손실 함수로 VAE를 학습합니다.
:::
::::

## 기능별로 찾아보기

<div class="zae-links">
<a href="api/trainer/index.html"><strong>Trainer</strong><span>학습 루프, 진행 상태, Add-on</span></a>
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
<a href="guide/index.html"><strong>사용자 가이드</strong><span>구성 요소를 함께 쓰는 방법과 주의할 점</span></a>
<a href="guide/architectures.html"><strong>논문과 다른 점</strong><span>구현이 논문과 다른 부분과 확인 방법</span></a>
<a href="guide/migration.html"><strong>업그레이드</strong><span>버전별 새 기능과 수정할 코드</span></a>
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
