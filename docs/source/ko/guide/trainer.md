# Trainer

## 왜 상속을 사용하나요?

분류에서는 로짓과 클래스 ID, 세그멘테이션에서는 마스크, 복원에서는 예측값과 깨끗한 원본의 차이를 기록할 수 있습니다. 이런 결정은 실험에 따라 달라지며 옵티마이저 루프가 담당할 일이 아닙니다.

[Trainer](../api/trainer/Trainer)를 상속하고 `train_step(batch)`과 `test_step(batch)`을 구현합니다. 학습 시 미분 가능한 스칼라 `loss`를 포함하는 딕셔너리를 반환하고, 필요하면 로깅할 텐서를 추가합니다. 문제별 step 안에서 backward 또는 optimizer.step을 직접 호출하지 않습니다.

```text
배치 → 장치 이동 → 문제별 순전파 및 손실 계산
     → 역전파 → clipping → 옵티마이저 갱신 → 스케줄링 → 로깅
```

평가는 test_step을 사용하며 그래디언트를 갱신하지 않습니다. 검증 DataLoader는 선택 사항이고, 장치는 문자열 대신 torch.device를 전달합니다.

## 진행 상태와 스케줄링

[ProgressChecker](../api/trainer/ProgressChecker)는 완료된 비어 있지 않은 학습 epoch, 성공적으로 로깅한 배치(평가 포함), 성공한 옵티마이저 업데이트를 구분합니다. 배치 스케줄러는 실제 업데이트 성공 시, epoch 스케줄러는 비어 있지 않은 학습 epoch 완료 시 진행합니다. 빈 epoch 시도는 완료로 기록하지 않습니다.

```{versionchanged} 0.8.0
ProgressChecker가 epoch, 배치, 업데이트를 따로 셉니다.
```

super를 호출하지 않는 run_batch/run_epoch 재정의는 생략한 훅과 진행 상태의 책임을 직접 갖습니다. PrecisionMixerAddon은 같은 훅을 사용합니다. MultiGPUAddon은 이 훅을 기준으로 데이터를 나누고 프로세스를 조율합니다. 저장과 재개는 [Add-on 안내](addons.md)를 참고하세요.

## 학습 중 출력

터미널과 노트북에서는 step이 반환한 모든 숫자의 현재 평균이 진행 막대에 표시됩니다. 에폭이 끝나면 결과 한 줄이 남습니다.

```text
Epoch 1/3 | train_loss: 1.4011, train_acc: 0.2917 | valid_loss: 1.3242, valid_acc: 0.3125
```

- `valid_`는 에폭마다 하는 검증, `test_`는 test 모드로 따로 실행한 평가입니다. 코드에서는 `test_step`, `test_metrics`처럼 둘 다 test라는 이름을 씁니다.
- `metric_on_epoch_end`의 결과도 같은 줄에 표시되며, 이름이 같은 평균을 대신합니다.
- `print`와 경고는 막대 위에 표시되고, 학습 중에도 `input()`과 `breakpoint()`를 사용할 수 있습니다.
- 파일, 파이프, CI 로그에는 막대가 없습니다. 에폭마다 한 줄, 에폭 중에는 30초마다 한 줄이 기록됩니다.
- 이 줄은 stderr로 나가므로, Airflow의 Python 작업에서는 경고나 오류로 표시됩니다. `run`을 `with contextlib.redirect_stderr(sys.stdout):`로 감싸면 일반 로그로 나옵니다.
- step이 반환한 숫자는 에폭이 끝날 때까지 메모리(RAM)에 남습니다. loss는 학습 내내 보관하며, `loss_history_train`이나 `get_loss_history()`로 읽기 전까지는 하나에 8바이트만 씁니다.
- `log_bar=False`이면 막대 대신 배치마다 출력합니다.
- `trainer.set_log_every(100)`을 호출하면 배치 100개마다 그 구간의 평균을 한 줄로 남깁니다. 터미널에서는 막대 위에, 파일에도 기록됩니다. 30초마다 나오는 줄과 배치마다 나오는 줄을 대신합니다. 검증 결과는 에폭 줄에만 나옵니다. GPU가 여러 개면 첫 번째 GPU의 평균입니다.

```text
Epoch 1/10 train 100/938 | loss: 0.8312, acc: 0.7540, LR: 1.000e-03
Epoch 1/10 train 200/938 | loss: 0.3907, acc: 0.8859, LR: 1.000e-03
```

```{versionadded} 1.1.0
`set_log_every`
```

```{versionchanged} 1.0.0
에폭의 결과 줄에 기록한 모든 숫자의 평균이 표시됩니다. test 모드도 같습니다.
```

(watching-a-training)=
## 학습 화면 보기

`zae watch`는 터미널을 학습 화면으로 씁니다. 맨 위에는 모든 숫자의 차트, 그 아래 `progress` 상자에는 현재 배치의 진행 상태, `log` 상자에는 스크립트의 최근 출력이 표시됩니다.

```bash
zae watch python train.py
```

스크립트를 백그라운드에서 실행하고 화면을 엽니다. 스크립트는 고칠 필요가 없습니다. 화면을 닫거나 접속이 끊겨도 학습은 계속됩니다. 아무 터미널에서나 `zae watch`를 실행하면 다시 볼 수 있습니다.

| 키 | 동작 |
| --- | --- |
| q | 화면 닫기. 학습은 계속됨 |
| ← → | 다른 지표 보기 |
| Enter | 차트 하나를 크게 보기 |
| t | 에폭과 스텝 전환 |
| s | 현재 배치까지 마치고 학습 중단. 먼저 확인을 받음 |

키는 영문 입력 상태에서 누르세요. 한글 입력 상태에서는 입력기가 글자를 조합하느라 키를 전달하지 않습니다.

- 파란색은 학습, 주황색은 검증입니다. loss나 accuracy처럼 이름으로 좋은 방향을 알 수 있는 지표는 가장 좋은 검증 결과에 ★가 표시됩니다.
- 첫 에폭 동안에는 최근 배치의 값을 대신 그립니다. 스텝 기준에서는 파랑이 최근 배치의 값이고, 주황은 에폭마다 검증 결과를 한 점씩 이은 선입니다.
- `zae watch --list`는 기록된 학습 목록을 보여줍니다. `zae watch --run 이름`으로 끝난 학습도 다시 볼 수 있습니다.
- `zae watch --split python train.py`는 차트 아래에 명령창을 남깁니다. tmux가 필요하며 Windows에는 없으므로 다른 창을 사용하세요.
- 중단할 때 끝나지 않은 에폭은 저장되지 않습니다. [이어서 학습](addons.md#저장과-재개)하려면 StateManagerAddon의 `checkpoint_every`를 사용하세요.
- Airflow, cron, CI처럼 터미널이 없는 곳에서는 화면이 나오지 않습니다. 스크립트를 앞에서 실행하며 로그와 종료 코드를 그대로 전달하고, 기록도 남깁니다. 차트는 같은 컴퓨터, 같은 사용자의 터미널에서 `zae watch`로 볼 수 있습니다.
- 백그라운드에서는 스크립트가 입력을 받을 수 없습니다. `breakpoint()`를 쓰려면 스크립트를 직접 실행하세요.

`nohup` 등으로 직접 실행하려면 환경 변수를 설정하거나 Trainer에 [WatchAddon](../api/trainer/WatchAddon)을 추가합니다.

```bash
ZAE_WATCH=1 nohup python train.py &
```

기록은 `~/.zae/watch`에 텍스트 파일로 저장됩니다. 위치는 `ZAE_WATCH_DIR`로 바꿀 수 있습니다. 기록한 숫자와 `zae watch`로 실행한 스크립트의 출력이 들어 있고, 직접 지울 때까지 남습니다.

```{versionadded} 1.1.0
```

## 학습 전 점검

`smoke`는 긴 학습을 시작하기 전에 몇 스텝만 실행해 보고, 에폭 전체의 시간과 메모리를 추정합니다.

```python
trainer.smoke(loader, valid_loader)
trainer.run(10, loader, valid_loader)
```

```text
Smoke test
  Training     1,000 steps x 0.52 s = 8 min 40 s
  Validation   200 steps x 0.21 s = 42.0 s
  One epoch    about 9 min 22 s
  GPU memory   6.2 GB of 15.6 GB
  Main memory  210 MB more, 24.0 GB free
  Result       ready to train
```

- 학습 5스텝과 검증 2스텝을 실행합니다. `steps=20`처럼 늘리면 더 정확해집니다. 첫 스텝은 준비 작업이 섞이므로 시간 계산에서 뺍니다.
- 오류가 나거나, loss가 정상 숫자가 아니거나, 메모리가 부족하면 학습이 시작되기 전에 스크립트를 멈춥니다.
- 모델, optimizer, 스케줄러, 난수, 기록을 모두 되돌립니다. 학습 결과는 `smoke` 없이 실행할 때와 같습니다.
- Lifecycle 애드온은 시작하지 않습니다. MLflow나 W&B에 기록하거나 체크포인트를 저장하지 않습니다.
- 에폭 뒤쪽의 더 큰 배치, GPU를 쓰는 다른 프로그램, `metric_on_epoch_end`가 모든 출력을 합칠 때 쓰는 메모리는 미리 알 수 없습니다.
- step이 리스트 같은 객체 안에서 바꾼 내용과 데이터셋의 상태는 되돌리지 않습니다.
- 여러 장치를 쓰는 학습은 아직 지원하지 않습니다.

```{versionadded} 1.0.0
```

## 에폭 지표와 출력

step이 반환한 `output` 같은 텐서는 쓰는 곳이 있을 때만 보관합니다.

| 상황 | 출력 |
| --- | --- |
| `metric_on_epoch_end`나 Lifecycle 애드온을 직접 만들고 `run` 실행 | 에폭이 끝날 때까지 보관. 256MB를 넘으면 임시 파일로 옮김 |
| 둘 다 없이 `run` 실행 | 보관하지 않음 |
| `inference`, `run_epoch`와 `run_batch` 직접 호출 | 보관 |

- loss와 정확도 같은 숫자는 항상 보관합니다.
- 임시 파일로 옮긴 출력도 `log_train`과 `log_test`에서 일반 텐서처럼 쓸 수 있습니다. 파일은 쓰는 곳이 없어지면 시스템이 지웁니다.
- `torch.cat(self.log_test["output"])`은 모든 출력을 다시 메모리로 읽습니다. 많은 지표는 그럴 필요가 없습니다. 아래 예시는 배치마다 작은 행렬만 보관하며, F1 점수는 같습니다.

```python
def test_step(self, batch):
    x, y = batch
    output = self.model(x)
    matrix = confusion_matrix(y, output.argmax(1), num_classes=10)
    return {"loss": nn.functional.cross_entropy(output, y), "output_matrix": matrix}

def metric_on_epoch_end(self):
    if self.mode == "train":
        return {}
    matrix = sum(self.log_test["output_matrix"])
    return {"f1": f_beta_from_mat(matrix, beta=1.0, num_classes=10, average="macro").item()}
```

- 이름에 `output`이 들어간 값은 진행 막대에 표시하지 않습니다.

```{versionchanged} 1.0.0
이전에는 에폭이 끝날 때까지 모든 출력을 메모리에 보관했습니다.
```

## 모델 컴파일

[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)로 모델을 컴파일한 다음 trainer에 전달합니다.

```python
model = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters())
trainer = MyTrainer(model, device, "train", optimizer)
```

`save_model`과 StateManagerAddon은 원래 모델의 이름으로 파일을 저장합니다. 컴파일 여부와 상관없이 파일을 불러올 수 있고, 컴파일 없이 시작한 학습을 컴파일해서 이어가거나 그 반대로도 할 수 있습니다.

- 첫 배치는 더 오래 걸리며, 1분 이상 걸릴 수도 있습니다. CPU에서 기본 백엔드를 쓰려면 C++ 컴파일러가 필요합니다.
- 반올림 때문에 결과가 조금 다를 수 있습니다. Dropout은 다른 난수를 쓸 수 있습니다.
- 여러 GPU를 쓸 때는 `torch.compile(model)`을 사용하세요. `model.compile()`로 컴파일한 모델은 `run`이 시작한 프로세스에서 컴파일 없이 학습되며, MultiGPUAddon이 이를 경고합니다.
- Trainer 없이 파일을 불러올 때는 `torch.compile`을 적용하기 전의 원래 모델에 불러오세요.

```{versionadded} 0.10.0
컴파일한 모델의 파일을 원래 모델에서 불러올 수 있습니다.
```

[CPU 첫 학습 예제](../getting-started/quickstart)에서 완전한 문제별 서브클래스를 확인할 수 있습니다.
