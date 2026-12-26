# zae-engine

**PyTorch 기반 AI 연구를 위한 모듈형 도구입니다.**

연구 문제와 실험 로직에 집중하면서 반복적인 엔지니어링 구성 요소를 재사용합니다. 전체 학습 체계를 사용하거나 필요한 모델, 데이터, 손실 함수, 평가 지표, 스케줄러만 독립적으로 선택할 수 있습니다.

```bash
pip install zae-engine
```

PyPI에 공개된 패키지와 이 문서의 소스 버전은 다를 수 있습니다. 예제를 실행하기 전에 [설치 및 버전 선택](getting-started/install)을 확인하세요.

<div class="zae-home-grid">
<a href="getting-started/index.html"><strong>시작하기</strong>설치 환경을 선택하고 첫 번째 실험을 실행합니다.</a>
<a href="guide/index.html"><strong>사용자 가이드</strong>구성 요소의 역할과 조합 방법을 확인합니다.</a>
<a href="tutorials/index.html"><strong>튜토리얼</strong>독립 실행 가능한 작은 연구 예제를 실습합니다.</a>
<a href="api/index.html"><strong>API 레퍼런스</strong>시그니처, 인자, 공개 import 경로를 확인합니다.</a>
</div>

## 설계의 핵심

- **연구와 실행의 분리.** Trainer를 상속하고 문제별 순전파와 손실 계산을 구현합니다. 학습 루프를 매번 작성하지 않아도 됩니다.
- **조합과 확장.** 기존 PyTorch 모듈에 모델 빌더와 선택적인 Add-on을 조합합니다.
- **독립적인 사용.** 평가 지표, Collator, 모델, 스케줄러를 활용하기 위해 Trainer가 반드시 필요한 것은 아닙니다.
- **검증 범위의 명시.** 현재 구현과 아직 검증되지 않은 GPU, 체크포인트, 배포 목표를 구분합니다.

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
