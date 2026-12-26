# Add-ons

체크포인트 기록, 정밀도 처리, 분산 프로세스, 평가 지표 전달을 모든 문제별 서브클래스에서 새로 만들 필요는 없습니다. Add-on은 문제별 메서드를 유지하면서 학습 클래스를 확장합니다.

`Trainer.add_on(*classes)`는 Trainer 인스턴스가 아니라 새로운 클래스를 반환합니다. 구체적인 문제별 서브클래스를 인스턴스화하기 전에 확장할 수 있습니다. 기존 [AddOnBase](../api/trainer/AddOnBase) 계약은 apply에서 래핑된 서브클래스를 반환합니다.

| 구성 요소 | 역할 | 현재 제약 |
| --- | --- | --- |
| [StateManagerAddon](../api/trainer/StateManagerAddon) | 체크포인트 입출력 | 버전 기반 재개 및 스케줄러 상태 개선 예정 |
| [PrecisionMixerAddon](../api/trainer/PrecisionMixerAddon) | 연산 정밀도 관리 | 실제 AMP overflow 및 혼합 정밀도 검증 예정 |
| [MultiGPUAddon](../api/trainer/MultiGPUAddon) | 분산 학습 | 실제 멀티 GPU 검증 대기 |
| 웹 로거 | W&B / Neptune 선택 통합 | 인증이 필요한 연동은 CPU 테스트로 검증되지 않음 |

## 생명주기 Add-on

학습 이벤트에 반응하기만 하면 되는 Add-on에는 [LifecycleAddon](../api/trainer/LifecycleAddon)을 사용합니다. Trainer 메서드를 재정의해야 한다면 AddOnBase를 사용합니다. 두 방식은 한 번의 `add_on` 호출에서 함께 쓸 수 있습니다. 이 기능은 개발 버전에 포함되며 공개된 0.7.6에는 없습니다.

| 훅 | 실행 시점 |
| --- | --- |
| on_start | 첫 에포크 전에 한 번 |
| on_epoch_start | 주 로더를 순회하기 전마다 |
| on_batch_end | 검증을 포함해 배치가 기록될 때마다 |
| on_epoch_commit | 검증, 에포크 스케줄러, 진행도 갱신, check_better 이후 |
| on_stop | 중단이 요청된 실행이 오류 없이 끝날 때 한 번 |
| on_error | 실행이 실패했을 때. 예외는 다시 발생합니다 |
| cleanup | on_start가 성공한 Add-on마다 역순으로 한 번 |

- 훅은 trainer와 읽기 전용 [TrainingContext](../api/trainer/TrainingContext)를 받고, None 또는 [HookResult](../api/trainer/HookResult)를 반환합니다.
- 중단은 비어 있지 않은 다음 배치 전에 적용됩니다. 학습 또는 검증 배치가 남아 있으면 해당 에포크는 완료로 처리하지 않습니다. 훅 밖에서는 `trainer.request_stop(reason)`을 사용하며, 이 메서드는 플래그만 설정합니다.
- 페이로드는 타입을 검사해 Add-on ID별로 보관하고, 다음 실행이 시작되면 비웁니다.
- Add-on `__init__`의 키워드 전용 매개변수는 확장된 Trainer의 인자가 됩니다.
- `trainer.addon_state_dict()`와 `trainer.load_addon_state_dict(states)`로 버전이 있는 Add-on 상태를 다룹니다. StateManagerAddon은 아직 이 상태를 저장하지 않습니다.
- `run_epoch`, `run_batch`, `inference`를 직접 호출하면 이벤트가 발생하지 않습니다.

```{literalinclude} /examples/lifecycle_addon.py
:language: python
```

## 현재 제약

[AddOnSpec](../api/trainer/AddOnSpec)은 Add-on이 제공하는 기능, 필요한 기능, 충돌 대상을 기록합니다. 아직 이 관계를 검사하지 않으며 Add-on은 나열한 순서대로 실행됩니다. 모든 순서나 조합이 안전하다고 가정하지 마세요. 충돌 검증과 자동 정렬은 계획된 작업입니다.
