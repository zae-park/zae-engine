# Add-ons

체크포인트 기록, 정밀도 처리, 분산 프로세스, 평가 지표 전달을 모든 문제별 서브클래스에서 새로 만들 필요는 없습니다. Add-on은 문제별 메서드를 유지하면서 학습 클래스를 확장합니다.

`Trainer.add_on(*classes)`는 Trainer 인스턴스가 아니라 새로운 클래스를 반환합니다. 구체적인 문제별 서브클래스를 인스턴스화하기 전에 확장할 수 있습니다. 기존 [AddOnBase](../api/trainer/AddOnBase) 계약은 apply에서 래핑된 서브클래스를 반환합니다.

| 구성 요소 | 역할 | 현재 제약 |
| --- | --- | --- |
| [StateManagerAddon](../api/trainer/StateManagerAddon) | 체크포인트 입출력 | 버전 기반 재개 및 스케줄러 상태 개선 예정 |
| [PrecisionMixerAddon](../api/trainer/PrecisionMixerAddon) | 연산 정밀도 관리 | 실제 AMP overflow 및 혼합 정밀도 검증 예정 |
| [MultiGPUAddon](../api/trainer/MultiGPUAddon) | 분산 학습 | 실제 멀티 GPU 검증 대기 |
| 웹 로거 | W&B / Neptune 선택 통합 | 인증이 필요한 연동은 CPU 테스트로 검증되지 않음 |

기존 Add-on의 모든 순서나 조합이 안전하다고 가정하지 않습니다. 결정적 충돌 검증 및 타입 기반 생명주기는 계획된 작업으로 현재 릴리스의 보장 사항이 아닙니다.
