# 첫 번째 학습 실험

Trainer는 바로 생성할 수 있는 분류기가 아니라 **추상 클래스**입니다. 연구자는 문제에 맞는 순전파와 손실 계산을 구현하고, Trainer는 장치 이동, 역전파, 옵티마이저 갱신, 스케줄링, 검증 모드, 로깅을 관리합니다.

이 예제에서는 결정적으로 생성한 이진 분류 데이터, 선형 PyTorch 모델, 학습 및 검증 데이터 분리를 사용합니다. CPU에서 두 번의 epoch를 완료하면서 정확히 여섯 번의 옵티마이저 업데이트를 수행합니다. 데이터 다운로드와 GPU는 필요 없습니다.

```{literalinclude} /examples/quickstart.py
:language: python
```

전체 코드를 `quickstart.py`로 저장한 뒤 `python quickstart.py`를 실행하세요. 모델 파라미터가 실제로 변경되는지, 진행 상태가 업데이트 횟수와 일치하는지 확인합니다. 합성 데이터에 관한 특정 정확도를 보장하지는 않습니다.

이후 [Trainer 가이드](../guide/trainer)와 [개별 모듈 활용 예제](../tutorials/components)를 참고하세요.
