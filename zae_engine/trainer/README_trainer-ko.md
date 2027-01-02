# Trainer 서브패키지 개요

**zae-engine** 라이브러리의 Trainer 서브패키지는 딥러닝 모델 학습을 관리하고 다양한 애드온을 통해 기능을 확장할 수 있는 강력한 도구를 제공합니다. `Trainer` 클래스는 학습 프로세스를 감독하는 핵심 구성 요소로, 사용자 정의 학습 및 테스트 단계를 구현할 수 있는 추상 메서드를 제공합니다. 애드온 시스템을 통해 사용자는 학습 워크플로우를 쉽게 확장하고 사용자화할 수 있습니다.

## 학습 루프 이전 안내 (P1-01)

`train_step`과 `test_step`의 딕셔너리 반환 규약 및 `Trainer.add_on(*classes)`, `AddOnBase.apply`의 동적 상속 방식을 유지합니다. 학습에는 미분 가능한 `loss`가 필요합니다. 전체 루프 대신 `_transfer_batch`, `_forward_loss`, `_backward`, `_clip_gradients`, `_optimizer_step`, `_step_scheduler`, `logging` 중 필요한 메서드를 재정의하세요. 예를 들어 업데이트를 건너뛰는 서브클래스는 다음과 같이 작성합니다.

```python
def _optimizer_step(self):
    if self.should_skip_update():
        return False
    return super()._optimizer_step()
```

옵티마이저가 정상적으로 None을 반환하면 성공으로 처리합니다. False를 반환하면 배치 스케줄러도 건너뜁니다. 예외는 호출자에게 전달됩니다. run, run_epoch, run_batch를 재정의하고 super를 호출하지 않으면 생략된 단계와 업데이트 집계를 직접 처리해야 합니다. PrecisionMixerAddon은 P1-04부터 이 단계들을 그대로 사용합니다. CPU에서 `precision='auto'`는 이제 오류 대신 fp32를 선택합니다.

- `progress_checker.completed_epochs`는 run에서 완료한 비어 있지 않은 학습 에포크 수입니다. `consumed_batches`는 검증·추론을 포함해 기록한 배치 수입니다. `optimizer_updates`는 후속 스케줄링이나 로깅 실패와 무관하게 성공한 업데이트를 셉니다. 기존 get_epoch와 get_step은 앞의 두 값에 각각 1을 더합니다. 반복 실행 시 init_state 전까지 누적합니다.
- None과 최상위 빈 컨테이너는 건너뜁니다. 딕셔너리 값, 튜플, 리스트를 재귀적으로 확인해 차원이 있는 텐서가 하나 이상이고 그 첫 차원이 모두 0일 때만 빈 배치로 판단합니다. 스칼라나 메타데이터만 있는 입력, (3, 0) 형태의 텐서, 정상 입력에 빈 주석이 섞인 배치는 유지합니다. 다른 배치 축을 쓰는 작업은 `_empty_batch(self, batch)`를 재정의하세요.
- 빈 회차는 반복 횟수만 소모하고 체크포인트 번호를 올리지 않습니다. 배치 스케줄러는 실제 갱신 성공 시에만 진행합니다. 에포크 스케줄러는 갱신을 모두 건너뛰어도 유효한 학습 배치를 처리한 에포크가 완료되면 한 번 진행합니다. 갱신 횟수 기준 정책에는 배치 스케줄러를 사용하세요. 검증 자체는 어느 스케줄러도 진행하지 않습니다. run_epoch 직접 호출 중 지표 계산을 포함해 예외가 발생하면 진입 모드를 복원하고 완료한 갱신은 유지합니다. 검증 후 에포크 스케줄러와 진행 상태를 차례로 갱신한 뒤 check_better에 completed_epochs에서 1을 뺀 번호를 전달합니다.
- SchedulerChain 자동 진행 시 한 번만 실행하는 단계도 각 자식의 초기 학습률부터 사용하며 전체 구간 종료 후 마지막 값을 유지합니다. step(epoch)을 명시하면 기존처럼 선택된 자식에게 인자를 전달합니다. 이전 실험 재현 시 단계 전환 지점의 학습률을 확인하세요.
- 스케줄러를 생략하거나 None으로 지정할 수 있습니다. ReduceLROnPlateau에는 배치 손실 또는 에포크 평균 검증 손실을 전달합니다. 검증 손실이 없으면 학습 손실을 사용합니다. metrics=로 값을 지정할 수 있습니다. 다른 스케줄러에는 기존 step(**kwargs)를 유지합니다. 별도 지표 규약은 `_step_scheduler(self, loss, /, **kwargs)`로 재정의하세요. SchedulerChain 생성 시 중복 호출을 제거해 첫 자식의 초기 학습률부터 시작합니다. 이전 실험을 재현할 때 첫 학습률을 확인하세요.

## Add-on 규약 (P1-02, P1-03)

기존 `AddOnBase.apply` Add-on은 그대로 동작합니다. 선택 사항인 `addon_spec`으로 고정 ID를 지정할 수 있고, `Trainer.addon_specs()`로 설치된 Add-on을 확인합니다. 이벤트에 반응하는 Add-on은 `LifecycleAddon`을 상속합니다. `Trainer.run`이 타입이 정해진 훅을 호출하며, `trainer.request_stop(reason)`은 다음 안전한 배치 경계에서 학습을 멈춥니다. 생명주기 Add-on이 설치된 상태에서 run을 중첩 호출하면 RuntimeError가 발생합니다. `add_on`은 선언한 관계를 검사해 순서를 정하고, 잘못된 조합이면 `AddOnError`를 발생시킵니다. 같은 Add-on 클래스를 두 번 설치하면 이제 오류입니다. [Add-on 안내](../../docs/source/ko/guide/addons.md)를 참고하세요.

## 주요 클래스 및 기능

### Trainer

`Trainer`는 모델의 학습 루틴을 관리하기 위해 설계된 추상 기본 클래스입니다. 사용자는 이를 상속받아 학습(`train_step`)과 테스트(`test_step`) 중 수행할 동작을 정의해야 합니다.

#### 주요 속성
- **model**: 학습할 모델(`torch.nn.Module`).
- **device**: 모델 학습을 위한 디바이스(예: 'cuda' 또는 ['cuda:0', 'cuda:1']).
- **optimizer**: 학습에 사용되는 옵티마이저(`torch.optim.Optimizer`).
- **scheduler**: 학습률 스케줄러(`torch.optim.lr_scheduler._LRScheduler`).
- **log_bar**: 학습 중 진행 바를 표시할지 여부.
- **log_every**: 배치 N개마다 평균을 한 줄로 기록. 기본값 0은 사용하지 않음.
- **gradient_clip**: 그래디언트 클리핑 값(기본값: 0.0).
- **log_train & log_test**: 현재 epoch의 step이 반환한 값의 목록. `run`에서 텐서 같은 출력은 `metric_on_epoch_end`를 재정의했거나 직접 만든 Lifecycle 애드온이 있을 때만 보관합니다.

#### 주요 기능
- **디바이스 관리**: 모델과 데이터를 적절한 디바이스에 할당하여 단일 GPU 및 다중 GPU 학습을 지원합니다.
- **배치 처리**: 학습 또는 테스트 모드에서 각 배치를 처리하며, 학습 모드에서는 역전파도 수행합니다.
- **로그 관리**: 각 epoch 또는 배치에서 손실 및 기타 메트릭 정보를 수집하고, 로그를 저장하거나 출력할 수 있습니다.
- **그래디언트 클리핑**: 학습 중 그래디언트 폭발을 방지하기 위해 그래디언트를 선택적으로 클리핑할 수 있습니다.
- **스케줄러 통합**: 학습률 스케줄러를 epoch 또는 배치 수준에서 적용하여 학습 과정을 적응적으로 제어합니다.
- **상태 저장 및 불러오기**: 모델 가중치를 저장하고 저장된 가중치를 불러와 추론 또는 학습을 이어갈 수 있습니다.

#### 주요 메서드
- **train_step(batch)**: 각 학습 단계에서 수행할 동작 정의.
- **test_step(batch)**: 각 테스트 단계에서 수행할 동작 정의.
- **smoke(loader, valid_loader)**: 몇 스텝만 실행해 epoch의 시간과 메모리를 추정하고 상태를 되돌림. `run` 전에 호출.
- **run(n_epoch, loader, valid_loader)**: 지정된 epoch 수만큼 학습 또는 테스트 실행.
- **run_epoch(loader)**: 단일 epoch 동안 학습 또는 테스트 실행.
- **run_batch(batch)**: 단일 배치에 대한 학습 또는 테스트 실행.
- **add_on(*add_on_cls)**: 애드온을 통해 `Trainer` 클래스의 기능 확장.
- **metric_on_epoch_end()**: 각 epoch 종료 시 사용자 정의 메트릭을 정의하고 `log_train` 및 `log_test`를 활용할 수 있음.

### ProgressChecker

`ProgressChecker`는 학습 또는 테스트 진행 상황을 추적하는 도우미 클래스입니다. epoch 및 단계 수를 관리하여 사용자가 학습 상태를 쉽게 모니터링할 수 있도록 합니다.

---

## 애드온 기능

Trainer 서브패키지는 `AddOnBase` 클래스를 통해 분산 학습, 상태 관리 및 웹 로깅과 같은 기능을 확장할 수 있습니다.

### 주요 애드온

#### StateManagerAddon
모델 상태, 옵티마이저 상태 및 스케줄러 상태를 저장하고 불러오는 기능을 제공합니다. `.ckpt` 및 `.safetensor` 형식을 지원하여 보안성과 유연성을 제공합니다. `checkpoint_every=1`을 지정하면 에포크마다 resume.ckpt도 저장하며, `load_checkpoint()`로 이어서 학습합니다.

#### MultiGPUAddon
DDP(Distributed Data Parallel)를 사용하여 여러 GPU에서 분산 학습을 지원합니다. PyTorch의 분산 학습 유틸리티와 통합되어 대규모 모델의 학습 속도를 크게 향상시킬 수 있습니다.

#### SignalHandlerAddon
Ctrl+C나 SIGTERM을 받으면 다음 배치 전에 학습을 멈춥니다. `run`은 정상적으로 반환되고 이유는 `trainer.stop_reason`에 남습니다. `checkpoint_every`를 켜 두면 마지막으로 저장된 에포크부터 이어서 학습할 수 있습니다.

#### WatchAddon
`zae watch`로 볼 수 있게 학습을 기록합니다. 아무 터미널에서나 차트와 진행 상태를 볼 수 있습니다. `zae watch python train.py`로 실행하면 이 Add-on 없이도 됩니다.

#### MLflowLoggerAddon
학습을 MLflow에 기록합니다. 로컬 파일과 서버를 모두 쓸 수 있으며, 권장하는 로거입니다. `pip install "zae-engine[mlflow]"`로 설치하고 `mlflow ui`로 결과를 봅니다.

#### WandBLoggerAddon
Weights & Biases(WandB)를 사용하여 학습 프로세스를 실시간으로 모니터링할 수 있습니다. 학습 메트릭을 자동으로 로깅하며, 사용자는 원격으로 진행 상황을 추적할 수 있습니다. Neptune 서비스가 2026년 3월에 종료되어 NeptuneLoggerAddon은 제거했습니다.

---

## 사용 예제

### 기본 사용법

```python
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import MLflowLoggerAddon, StateManagerAddon

# StateManager 및 MLflowLogger 애드온 추가
MyTrainer = Trainer.add_on(StateManagerAddon, MLflowLoggerAddon)

trainer = MyTrainer(
    model=my_model,
    device='cuda',
    mode='train',
    optimizer=my_optimizer,
    scheduler=my_scheduler,
    save_path='./checkpoints',
)
trainer.set_mlflow(experiment="my_project")

trainer.run(n_epoch=10, loader=train_loader, valid_loader=valid_loader)
```

### 고급 기능: MultiGPUAddon 사용

`MultiGPUAddon`은 여러 GPU에서 모델을 병렬로 학습시킬 수 있는 강력한 도구입니다. 이 애드온은 PyTorch의 DDP(Distributed Data Parallel)를 활용하여 모든 GPU에서 모델과 데이터를 올바르게 동기화합니다.

#### MultiGPUAddon을 활용한 학습 예제

```python
import os
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons.mpu import MultiGPUAddon
from zae_engine.schedulers import CosineAnnealingScheduler

# 더미 데이터셋
class DummyDataset(Dataset):
    def __init__(self, size):
        self.data = torch.rand(size, 10)
        self.labels = (self.data.mean(dim=1) > 0.5).long()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# MultiGPUTrainer 정의
class MultiGPUTrainer(Trainer.add_on(MultiGPUAddon)):
    def train_step(self, batch):
        data, labels = batch
        outputs = self.model(data)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        return {'loss': loss}

    def test_step(self, batch):
        return self.train_step(batch)

# 메인 함수
def main():
    device_list = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
    assert len(device_list) > 1, "이 스크립트는 여러 GPU에서 실행되어야 합니다."

    # 데이터셋 및 데이터로더
    dataset = DummyDataset(1000)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 모델, 옵티마이저 및 스케줄러 설정
    model = nn.Linear(10, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = CosineAnnealingScheduler(optimizer=optimizer, total_iters=100)

    # Trainer 인스턴스 생성 및 학습 실행
    trainer = MultiGPUTrainer(
        model=model,
        device=device_list,
        mode='train',
        optimizer=optimizer,
        scheduler=scheduler,
    )
    
    trainer.run(n_epoch=10, loader=train_loader)
    torch.save(model.state_dict(), 'dummy_model_mgpu.pth')
    print("모델이 'dummy_model_mgpu.pth'로 저장되었습니다.")

if __name__ == "__main__":
    main()
```

---

### FAQ 및 일반적인 문제

- **Q: 여러 GPU를 사용할 때 학습 속도가 느려지는 이유는 무엇인가요?**
  **A**: 배치 크기가 충분히 큰지 확인하세요. DDP는 작업이 GPU 간에 균등하게 분배될 때 가장 잘 작동합니다. 데이터 로딩이 최적화되었는지도 확인하세요.

- **Q: 사용자 정의 메트릭을 추가하려면 어떻게 해야 하나요?**
  **A**: Trainer 서브클래스에서 `metric_on_epoch_end()` 메서드를 재정의하고 사용자 정의 메트릭 딕셔너리를 반환하세요.

- **Q: 긴 학습 중에 메모리가 부족해지지 않을지 미리 알 수 있나요?**
  **A**: `trainer.run(...)` 전에 `trainer.smoke(loader, valid_loader)`를 호출하세요. [학습 전 점검](../../docs/source/ko/guide/trainer.md#학습-전-점검)을 참고하세요.

---

