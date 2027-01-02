# Add-ons

체크포인트 기록, 정밀도 처리, 분산 프로세스, 평가 지표 전달을 모든 문제별 서브클래스에서 새로 만들 필요는 없습니다. Add-on은 문제별 메서드를 유지하면서 학습 클래스를 확장합니다.

`Trainer.add_on(*classes)`는 Trainer 인스턴스가 아니라 새로운 클래스를 반환합니다. 구체적인 문제별 서브클래스를 인스턴스화하기 전에 확장할 수 있습니다. 기존 [AddOnBase](../api/trainer/AddOnBase) 계약은 apply에서 래핑된 서브클래스를 반환합니다.

| 구성 요소 | 역할 | 현재 제약 |
| --- | --- | --- |
| [StateManagerAddon](../api/trainer/StateManagerAddon) | 최고 성능 모델 저장과 학습 재개용 체크포인트 | 끝난 에포크부터만 재개 |
| [PrecisionMixerAddon](../api/trainer/PrecisionMixerAddon) | 연산 정밀도 관리 | CPU와 CUDA GPU 한 장에서 검증. GPU 두 장에서는 fp32와 fp16을 검증, bf16은 미검증 |
| [MultiGPUAddon](../api/trainer/MultiGPUAddon) | 장치마다 프로세스 하나씩 실행 | CPU와 Linux 컴퓨터 한 대의 GPU 두 장에서 프로세스 두 개로 검증. 세 장 이상과 여러 컴퓨터는 미검증 |
| [MLflowLoggerAddon](../api/trainer/MLflowLoggerAddon) | [MLflow 로깅](#mlflow-logging), 권장 | mlflow 옵션 필요. 로컬 파일과 로컬 서버로 검증 |
| [WandBLoggerAddon](../api/trainer/WandBLoggerAddon) | W&B 로깅 | web_log 옵션 필요. 오프라인으로 검증, 실제 서비스는 미검증 |
| [SignalHandlerAddon](../api/trainer/SignalHandlerAddon) | Ctrl+C와 SIGTERM에서 안전하게 중단 | 여러 프로세스에서는 MultiGPUAddon 필요 |
| [WatchAddon](../api/trainer/WatchAddon) | [zae watch](trainer.md#watching-a-training)에서 볼 수 있게 학습을 기록 | 같은 컴퓨터의 학습만 볼 수 있음 |

## 저장과 재개

StateManagerAddon은 `save_path`에 두 종류의 파일을 저장합니다.

| 파일 | 저장 시점 | 용도 |
| --- | --- | --- |
| model.ckpt 또는 model.safetensor, optimizer.zae, scheduler.zae | loss가 개선될 때 | 최고 성능 모델 |
| resume.ckpt | 완료된 에포크 `checkpoint_every`회마다. 기본값 0은 저장하지 않음 | 학습 재개 |

학습을 이어 하려면 trainer를 이전과 똑같이 만들고 체크포인트를 불러옵니다. `run`은 추가로 실행할 에포크 수를 받으므로 남은 수만 전달합니다.

```python
MyTrainer = Trainer.add_on(StateManagerAddon)
trainer = MyTrainer(model, device, "train", optimizer, scheduler, save_path="./checkpoints", checkpoint_every=1)
if os.path.exists("./checkpoints/resume.ckpt"):
    trainer.load_checkpoint()
trainer.run(total_epochs - trainer.progress_checker.completed_epochs, train_loader, valid_loader)
```

- 체크포인트에는 모델, 옵티마이저, 스케줄러, fp16 스케일러, 진행도, 최저 loss, 난수 상태, 생명주기 Add-on 상태가 들어 있습니다.
- 학습은 항상 저장된 에포크가 끝난 지점부터 이어집니다. 그 뒤에 진행한 작업은 다시 실행합니다.
- 모델, 데이터, 연산이 결정적일 때만 중단 없이 학습한 결과와 같습니다. DataLoader에 따로 지정한 generator와 persistent worker의 상태는 저장하지 않습니다.
- 파일이 손상됐거나 안전하지 않거나 다른 설정에서 만들어졌다면 [CheckpointError](../api/trainer/CheckpointError)가 발생하고 trainer는 바뀌지 않습니다. 부분 복원은 지원하지 않습니다. 모델만 불러오려면 이 파일이나 model.ckpt를 `apply_weights(filename)`에 전달하세요.
- `save_checkpoint()`는 두 `run` 사이에서 체크포인트를 저장합니다. 마지막 `run`이 에포크 도중에 멈췄거나 실패했다면 CheckpointError가 발생합니다. 정상 파일을 끝나지 않은 에포크로 덮어쓰지 않기 위해서입니다.
- `checkpoint_every`가 1보다 크면 재개한 뒤 일부 에포크를 다시 학습합니다. 이때 결과가 달라지면 중단 전에 저장한 더 좋은 model.ckpt를 덮어쓸 수 있습니다.
- 저장이 중단되면 이전 파일이 유지됩니다. 이때 남은 `.tmp` 파일은 삭제해도 됩니다.
- 이어서 학습할 때 로거와 WatchAddon은 추가하거나 빼거나 바꿔도 됩니다. 상태가 있는 다른 Add-on은 저장할 때와 같아야 하며, 다르면 `load_checkpoint(strict=False)`를 써야 합니다.
- 사용자 정의 스케줄러와 Add-on의 상태에는 텐서, 숫자, 문자열, 리스트, 딕셔너리만 넣을 수 있습니다.
- MultiGPUAddon을 쓰면 rank 0이 모든 프로세스의 난수 상태를 파일 하나에 저장합니다. 프로세스 수를 바꿔 재개할 수도 있지만 결과는 달라집니다. 생명주기 Add-on의 상태는 rank 0의 것만 저장합니다.

## 안전하게 멈추기

SignalHandlerAddon은 Ctrl+C와 SIGTERM을 받으면 학습을 안전하게 멈춥니다. `checkpoint_every`와 함께 쓰면 나중에 이어서 학습할 수 있습니다.

```python
MyTrainer = Trainer.add_on(SignalHandlerAddon, StateManagerAddon)
trainer = MyTrainer(model, device, "train", optimizer, save_path="./checkpoints", checkpoint_every=1)
trainer.run(10, train_loader)
if trainer.stop_reason:
    sys.exit(1)
```

- 첫 신호를 받으면 다음 배치 전에 멈춥니다. 이때 `run`은 정상적으로 반환되므로 `trainer.stop_reason`을 확인하세요. 중단 요청이 없었다면 None입니다.
- 두 번째 신호는 원래 방식대로 처리합니다. Ctrl+C라면 KeyboardInterrupt가 발생합니다.
- 끝나지 않은 에포크는 저장하지 않습니다. 마지막으로 저장된 에포크부터 이어집니다.
- SIGKILL, 정전, Windows의 강제 종료는 처리할 수 없습니다. 이 경우에도 마지막으로 저장이 끝난 체크포인트는 남습니다.

## 여러 GPU로 학습하기

MultiGPUAddon은 장치마다 프로세스를 하나씩 실행합니다. 장치 목록을 넘기고 평소처럼 `run`을 호출합니다.

```python
if __name__ == "__main__":
    MyTrainer = Task.add_on(MultiGPUAddon, StateManagerAddon)
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    trainer = MyTrainer(model, devices, "train", optimizer, save_path="./checkpoints")
    trainer.run(10, train_loader, valid_loader)
```

`run`은 프로세스를 시작하고, 끝나면 모델, optimizer, 진행 상태, 로그, 지표를 이 trainer로 다시 가져옵니다. `Task`와 여기서 쓰는 클래스와 함수는 모듈 최상위에 정의해야 합니다. 프로세스마다 스크립트를 다시 불러오므로 `if __name__ == "__main__":`를 빼면 안 됩니다.

`torchrun --nproc-per-node=2 train.py`로 스크립트를 시작할 수도 있습니다. `torch.device("cuda")`를 넘기면 프로세스마다 다른 GPU를 사용합니다. 함수 안에서 정의한 클래스도 쓸 수 있습니다. 여러 컴퓨터에서도 실행할 수 있지만 검증하지는 않았습니다. PyTorch 2.13의 torchrun은 Windows에서 시작되지 않습니다. Windows용 빌드에 libuv가 없기 때문입니다. 이때는 위의 `run` 방식을 사용하세요.

torchrun으로 시작한 프로세스는 모두 같은 진행도, 최저 loss, 학습률에서 출발해야 합니다. 재개할 때는 모든 프로세스가 같은 resume.ckpt를 불러와야 합니다. 이 파일은 rank 0만 저장하므로, 여러 컴퓨터를 쓴다면 파일을 복사하거나 공유 디렉터리를 사용하세요. 상태가 서로 다르면 ValueError가 발생합니다.

- 배치 크기는 프로세스마다 적용됩니다. 배치 크기 16인 프로세스 두 개는 배치 크기 32인 프로세스 하나처럼 학습합니다.
- 학습 데이터는 똑같이 나누며, 필요하면 일부 샘플을 반복합니다. 검증 배치는 반복하지 않습니다.
- `metric_on_epoch_end`는 모든 프로세스의 로그를 모아 rank 0에서 실행됩니다. 이 메서드를 만들면 모든 프로세스의 출력이 rank 0의 메모리에 모이므로, step에서는 필요한 값만 반환하세요.
- 모델은 DDP로 감싸집니다. `train_step`에서 모델의 속성을 쓰려면 `self.model.module`을 사용하세요.
- 종료 신호나 중단 요청을 받으면 모든 프로세스가 함께 멈춥니다. 하나가 실패하면 모두 끝나고 `run`에서 그 오류가 발생합니다.
- 파일과 MLflow, W&B 로그는 rank 0만 기록합니다.
- Windows에서는 PyTorch 2.13이 CUDA 텐서를 합칠 때 비정상 종료되므로 CPU 메모리에서 기울기의 평균을 구합니다. 그만큼 느립니다. Windows CUDA에서는 `find_unused_parameters`, `static_graph`, SyncBatchNorm을 거부하므로 Linux를 사용하세요.
- 직접 만든 sampler나 batch sampler, IterableDataset을 쓰는 로더는 거부합니다. 이 경우 torchrun으로 시작하고 DistributedSampler를 사용하세요.
- DistributedSampler는 두 방식 모두에서 쓸 수 있습니다. `run`은 rank와 프로세스 수를 알맞게 바꿉니다. DistributedSampler를 상속한 클래스는 torchrun으로 시작해야 합니다.
- loss 기록과 `consumed_batches`는 rank 0의 것만 담습니다. 에포크의 로그와 지표는 모든 프로세스를 포함합니다.
- optimizer hook은 프로세스로 전달되므로 모듈 최상위에 정의해야 합니다.

### GPU 한 장에 들어가지 않는 모델

기본 설정에서는 GPU마다 모델 전체를 올립니다. `strategy="fsdp"`를 주면 매개변수, 기울기, optimizer 상태를 GPU들이 나누어 가집니다(PyTorch의 FSDP2). 레이어는 필요할 때 하나씩 전체를 모아 계산합니다. 메모리는 줄지만 통신이 늘어나므로, 모델이 한 장에 들어간다면 기본 설정을 쓰세요.

```python
trainer = MyTrainer(model, devices, "train", optimizer, strategy="fsdp", save_path="./checkpoints")
```

모델은 CPU에서 만드세요. 결과는 반올림 차이를 빼면 기본 설정과 같고, 저장한 파일에는 모델 전체가 들어 있습니다. 어느 방식으로든, 장치 하나로도 이어서 학습할 수 있습니다.

- 기본적으로 `ModuleList`와 `Sequential`의 원소 중 다른 모듈을 포함하는 것을 하나씩 모읍니다. 이 패키지의 모델에는 이 설정이 맞습니다. 다른 모델은 `fsdp_layers=[MyBlock]`처럼 클래스를 지정하세요. 해당하는 레이어가 없으면 모델 전체를 한 번에 모으므로 optimizer 상태와 기울기의 메모리만 줄어듭니다.
- step에서는 `self.model(x)`만 호출하고 모델의 다른 메서드는 호출하지 마세요. `.module`은 없습니다.
- 프로세스마다 모델과 optimizer 상태 전체를 CPU 메모리에 보관합니다. 학습이 끝나면 모델은 CPU에 있고 `inference`도 CPU에서 실행됩니다. GPU로 평가하려면 `test` 모드로 `run`을 호출하세요.
- hook에서 `save_model`을 쓴다면 모든 프로세스에서 호출하세요. `torch.compile`로 만든 모델은 컴파일하지 않고 학습합니다.
- CUDA에서는 NCCL이 필요하므로 Windows GPU에서는 쓸 수 없습니다. CPU 프로세스 두 개로 검증했고, GPU에서는 아직 검증하지 않았습니다.

```{versionadded} 0.10.0
`strategy`, `fsdp_layers`, `fsdp_options`
```

### 컴퓨터 검사

```bash
zae doctor --distributed
```

CPU와 GPU에서 프로세스 두 개로 작은 모델을 학습하고, 실패하면 PyTorch와 zae-engine 중 어느 쪽 문제인지 알려 줍니다. GPU가 한 장이면 두 프로세스가 함께 쓰므로 GPU 간 통신은 검사하지 않습니다.

(mlflow-logging)=
## MLflow 로깅

학습 기록에는 MLflow를 권장합니다. 무료이며 계정이나 서버가 없어도 됩니다.

```bash
pip install "zae-engine[mlflow]"
```

```python
from zae_engine.trainer.addons import MLflowLoggerAddon

trainer = MyTrainer.add_on(MLflowLoggerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_mlflow(experiment="mnist")
trainer.run(10, loader, valid_loader)
```

결과는 현재 디렉터리의 `mlflow.db` 파일에 저장됩니다. 같은 디렉터리에서 아래 명령을 실행하고 브라우저에서 `http://127.0.0.1:5000`을 열면 볼 수 있습니다.

```bash
mlflow ui
```

왼쪽 위에서 "Model training"을 고른 뒤 실험과 run을 선택하세요. 차트는 "Model metrics" 탭에 있습니다.

모델, optimizer, 학습률, 배치 크기도 함께 기록합니다. `set_mlflow`는 호출하지 않아도 되고, 인자도 모두 생략할 수 있습니다.

| 인자 | 의미 |
| --- | --- |
| `experiment="mnist"` | 프로젝트 이름. 같은 이름의 학습을 묶어서 보여 줌 |
| `run_name="first try"` | 이번 학습의 이름. 생략하면 MLflow가 지음 |
| `hparams={"dropout": 0.1}` | 학습끼리 비교할 때 볼 값을 추가 |
| `tracking_uri="http://host:5000"` | 파일 대신 서버에 기록. 환경 변수 `MLFLOW_TRACKING_URI`로도 지정 가능 |

| MLflow의 이름 | 값 | 가로축 |
| --- | --- | --- |
| `loss`, `valid_loss`, `test_loss` | 학습, 검증, 별도 test 모드의 배치 | 처리한 배치 수 |
| `epoch/train_loss`, `epoch/valid_loss` | 에폭 평균과 `metric_on_epoch_end`의 결과 | 에폭 |

- 값은 백그라운드에서 전송합니다. 서버가 응답하지 않아도 학습은 계속되고, 값은 나중에 전송합니다. `run`이 끝날 때 1분 동안 응답이 없으면 빠진 값의 개수를 경고로 알려 줍니다.
- 1000번째 배치까지는 배치마다, 2000번째까지는 배치 2개의 평균을 기록하는 식으로 간격이 점점 넓어집니다. 배치가 100만 개여도 지표마다 약 7,500개, 2MB만 기록합니다. 에폭 평균은 항상 모든 배치로 계산합니다.
- 이후의 `run` 호출과 체크포인트에서 재개한 학습은 같은 MLflow run에 이어서 기록합니다. 재개한 뒤 반복한 스텝은 두 번 나타나고, 하이퍼파라미터는 처음 값을 유지합니다.
- 시작할 때 서버에 접속할 수 없으면 `run`이 1분 안에 오류를 내고 학습을 시작하지 않습니다.
- MLflow의 서버 주소는 프로그램 전체에 하나입니다. 그래서 `tracking_uri`는 나중에 실행하는, 주소를 따로 지정하지 않은 trainer에도 적용됩니다.
- step 안에서 `mlflow.log_artifact` 같은 함수를 호출하면 같은 run에 기록됩니다.
- MLflow는 익명 사용 통계를 개발사에 보냅니다. `MLFLOW_DISABLE_TELEMETRY=true`로 끌 수 있습니다.

```{versionadded} 1.1.0
```

## W&B 로깅

`set_wandb`를 호출하면 기록을 시작합니다. `wandb.init`의 인자를 그대로 받습니다.

```python
trainer = MyTrainer.add_on(WandBLoggerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_wandb(project="mnist")
```

이전 방식인 생성자 인자 `web_logger={"wandb": {...}}`도 계속 쓸 수 있습니다.

- W&B run은 `run`이 시작될 때 열리고 끝날 때 닫힙니다. 오류로 끝나면 실패로 표시됩니다.
- 학습 값은 이름을 그대로 쓰고, 검증 값에는 `valid_`, 완료된 에포크의 결과에는 `epoch/`가 앞에 붙습니다.
- 이후의 `run` 호출과 체크포인트에서 재개한 학습은 같은 W&B run에 이어서 기록합니다.
- `trainer.web_logger`는 `run`이 시작된 뒤부터 사용할 수 있습니다.

```{versionadded} 1.1.0
`set_wandb`
```

```{versionchanged} 1.0.0
검증 값의 이름이 `valid_`로 시작합니다. 이전에는 `test_`였습니다.
```

```{versionchanged} 0.8.0
이전에는 trainer를 만들 때 `trainer.web_logger`도 함께 생성됐습니다.
```

## 혼합 정밀도

PrecisionMixerAddon은 모드를 자동으로 고릅니다. 직접 지정하려면 `run` 전에 `set_precision`을 호출하세요. 학습을 이어서 할 때는 `load_checkpoint`보다 먼저 호출합니다.

```python
trainer = MyTrainer.add_on(PrecisionMixerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_precision("bf16")
```

생성자 인자 `precision="bf16"`도 같은 역할을 합니다.

| 값 | 동작 |
| --- | --- |
| auto | CUDA에서는 모든 장치가 bf16을 기본 지원하면 bf16, 아니면 fp16. CPU에서는 fp32 |
| fp32 | autocast를 사용하지 않음 |
| fp16 | 기울기 스케일링과 함께 autocast. CUDA 전용 |
| bf16 | 스케일링 없이 autocast. CPU 또는 bf16을 기본 지원하는 CUDA 장치 |
| 리스트 | 지원되는 첫 항목. 예: `["bf16", "fp16"]` |

지원하지 않는 모드는 다른 정밀도로 바꿔 실행하지 않고 ValueError를 발생시킵니다. 사용 중인 모드는 `trainer.active_precision`으로 확인합니다. `auto`나 리스트에서 앞선 모드를 쓸 수 없어 다른 모드를 고르면 경고 로그를 남깁니다. 예를 들어 bf16을 기본 지원하지 않는 GPU에서 fp16을 고를 때입니다. fp16에서는 스케일을 되돌린 기울기로 클리핑합니다. overflow로 건너뛴 업데이트는 배치 스케줄러와 `optimizer_updates`를 진행시키지 않습니다. fp16은 스케일이 안정될 때까지 처음 몇 번의 업데이트를 건너뛰는 경우가 많습니다.

```{versionadded} 1.1.0
`set_precision`
```

```{versionchanged} 0.9.0
다른 정밀도로 대체될 때 경고를 남깁니다.
```

## 생명주기 Add-on

학습 이벤트에 반응하기만 하면 되는 Add-on에는 [LifecycleAddon](../api/trainer/LifecycleAddon)을 사용합니다. Trainer 메서드를 재정의해야 한다면 AddOnBase를 사용합니다. 두 방식은 한 번의 `add_on` 호출에서 함께 쓸 수 있습니다.

```{versionadded} 0.8.0
LifecycleAddon.
```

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
- `trainer.addon_state_dict()`와 `trainer.load_addon_state_dict(states)`로 버전이 있는 Add-on 상태를 다룹니다. 재개용 체크포인트에 함께 저장됩니다.
- `run_epoch`, `run_batch`, `inference`를 직접 호출하면 이벤트가 발생하지 않습니다.

```{literalinclude} /examples/lifecycle_addon.py
:language: python
```

## Add-on 조합

[AddOnSpec](../api/trainer/AddOnSpec)은 다른 Add-on과의 관계를 선언합니다. `add_on`은 아무것도 적용하기 전에 선언을 검사하며, 다음 경우 [AddOnError](../api/trainer/AddOnError)가 발생합니다.

- 같은 Add-on을 두 번 설치한 경우
- 필요한 기능의 제공자가 없거나, 사용하는 기능의 제공자가 여럿인 경우
- 한쪽이 독점으로 선언한 기능을 다른 Add-on도 제공하는 경우
- 충돌한다고 선언된 Add-on을 함께 설치한 경우
- 선언한 순서가 순환하는 경우

기능을 제공하는 Add-on은 사용하는 Add-on보다 앞에 놓이고, `before`와 `after`를 따릅니다. 그 밖에는 입력한 순서를 유지합니다. `AddOnMerger(MyTrainer).resolve(A, B)`로 결과를 미리 볼 수 있습니다.

이어서 호출한 `add_on`은 이미 설치된 Add-on과 함께 검사하지만 그 순서를 바꾸지는 못합니다. 새 Add-on이 앞에 와야 한다면 한 번의 호출에 모두 전달하세요.

순서의 의미는 두 가지입니다.

| 종류 | 순서 |
| --- | --- |
| 메서드 재정의 | 마지막에 적용한 Add-on이 가장 바깥쪽입니다. 먼저 실행되고 `super()`로 나머지를 호출합니다 |
| 생명주기 훅 | 먼저 적용한 Add-on부터 실행됩니다. cleanup만 역순입니다 |

## 현재 제약

AddOnSpec이 없는 Add-on이나 `super()`를 호출하지 않는 재정의는 오류 없이 서로 영향을 줄 수 있습니다.

```{versionremoved} 0.8.0
2026년 3월에 Neptune 서비스가 종료되어 NeptuneLoggerAddon을 제거했습니다. WandBLoggerAddon이나 직접 만든 LifecycleAddon을 사용하세요.
```
