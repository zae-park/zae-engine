# 독립 컴포넌트 조합하기

모든 실험에 Trainer가 필요한 것은 아닙니다. 이 예제는 CollateBase로 샘플별 정규화를 적용하고, 재사용 가능한 BasicBlock으로 작은 CNN을 구성한 다음 accuracy로 클래스 예측을 평가합니다.

```{literalinclude} /examples/components.py
:language: python
```

`components.py`로 저장하고 `python components.py`를 실행하세요. 입력 배치 형태, 정규화 값, 출력 형태와 지표 범위를 검증합니다. 학습하지 않은 모델을 사용하므로 성능 벤치마크가 아니라 컴포넌트 조합 검증입니다.

구성 변경 방법은 [모델](../guide/models), [데이터](../guide/data), [손실 함수 및 평가 지표](../guide/objectives)를 참고하세요.
