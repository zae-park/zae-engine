# 데이터와 전처리

Dataset은 한 개의 샘플을 정의하고 Collator는 샘플을 변환하여 배치로 만드는 방법을 정의합니다. 서로 다른 입력 및 라벨 표현을 실험할 때 유용한 구분입니다.

[CollateBase](../api/data/CollateBase)는 딕셔너리 레코드를 받아 등록된 함수를 샘플별로 순서대로 적용한 뒤 지정된 키를 쌓아 배치를 구성합니다. x_key, y_key, aux_key를 문제에 맞게 설정하세요. 라벨의 배치 축은 유지되지만, 크기가 1인 나머지 축은 제거됩니다.

`DataLoader(..., collate_fn=collate)`로 PyTorch에 결합하거나, Collator를 직접 호출해 출력 형태를 검증할 수 있습니다. 호환되는 Parquet 데이터에는 [ParquetDataset](../api/data/ParquetDataset)을 사용할 수 있으며, 스키마 및 생성자 계약을 먼저 확인하세요.

[개별 컴포넌트 튜토리얼](../tutorials/components)에서 정규화한 입력과 스칼라 라벨을 결합하는 예제를 제공합니다.

[신호 분류](../tutorials/signal-classification), [분할](../tutorials/segmentation), [복원](../tutorials/reconstruction)의 정답 형태를 비교하세요. 정답의 형태는 모델 명칭이 아니라 연구 과제에 따라 달라집니다.

```{versionchanged} 0.9.0
SignalScaler, SignalFilter, UnifiedChunker의 계산을 바로잡아 이전 버전과 결과가 다릅니다. [업그레이드](migration.md)를 확인하세요.
```
