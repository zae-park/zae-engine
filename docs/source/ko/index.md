# zae-engine

**PyTorch 기반 AI 연구를 위한 모듈형 도구**

학습, 모델 구성, 데이터 처리, 손실 함수 및 평가 지표를 독립적으로 조합하고 연구 과제에 집중하세요.

<div class="zae-home-actions">
<a class="zae-primary" href="getting-started/quickstart.html">첫 실험 실행하기</a>
<a href="api/modules/index.html">전체 모듈 보기</a>
</div>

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

## 학습 및 활용

<div class="zae-home-grid">
<a href="getting-started/index.html"><strong>시작하기</strong>설치와 첫 학습 실행.</a>
<a href="guide/index.html"><strong>사용자 가이드</strong>구성 요소의 역할과 조합 방법.</a>
<a href="tutorials/index.html"><strong>튜토리얼</strong>분류, 분할, 복원, VAE 예제.</a>
<a href="api/index.html"><strong>API 레퍼런스</strong>시그니처, 매개변수, 반환값, 메서드.</a>
</div>

## 구성 요소 찾아보기

<div class="zae-component-grid">
<a href="api/trainer/index.html"><strong>Trainer</strong>학습 루프, 진행 상태, Add-on</a>
<a href="api/data/index.html"><strong>데이터</strong>Dataset, Collator, 전처리</a>
<a href="api/models/index.html"><strong>모델</strong>Foundation, Builder, 변환</a>
<a href="api/objectives/index.html"><strong>손실 함수 및 평가 지표</strong>학습 목표와 평가</a>
<a href="api/components/index.html"><strong>신경망 구성 요소</strong>Block, Layer, 활성화 함수</a>
<a href="api/schedulers/index.html"><strong>스케줄러</strong>학습률 스케줄</a>
<a href="api/operations/index.html"><strong>유틸리티</strong>연산, 예제</a>
<a href="api/modules/index.html"><strong>전체 모듈</strong>Python 패키지 계층 구조</a>
</div>

[개발, 검증 범위 및 릴리스](development/index)

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
