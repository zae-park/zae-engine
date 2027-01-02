# 업그레이드

버전마다 코드에서 달라지는 점을 최신 버전부터 정리합니다. 여러 버전을 건너뛴다면 사용하던 버전부터 아래에서 위로 모든 절을 확인하세요. 한 버전의 문서를 보려면 위쪽 메뉴에서 선택합니다.

## 1.0.0에서 1.1.0으로

바꿀 것이 없습니다. `zae watch`로 터미널에서 학습 화면을 볼 수 있습니다. [학습 화면 보기](trainer.md#watching-a-training)를 참고하세요. 학습 기록에는 새로 추가한 MLflowLoggerAddon을 권장하며, WandBLoggerAddon도 계속 쓸 수 있습니다. [MLflow 로깅](addons.md#mlflow-logging)을 참고하세요. 로거를 바꿔도 이전 resume.ckpt에서 이어서 학습할 수 있습니다.

## 0.10.0에서 1.0.0으로

| 0.10.0 | 1.0.0 | 해야 할 일 |
| --- | --- | --- |
| `DynOPool`을 더 이상 권장하지 않음 | 제거됨. import하면 오류 발생 | 이름을 `DynOPool1d`로 변경. 인자와 가중치는 같음 |
| MorphologicalLayer의 닫힘 연산(`c`)이 신호 양 끝의 구간을 줄이거나 지우고, 창 크기가 짝수이면 결과가 한 샘플 밀림 | 이 구간이 유지되고 결과가 밀리지 않음 | 닫힘 연산이나 짝수 창을 사용한 결과는 다시 계산. 홀수 창의 열림 연산은 결과가 같음. 이전 가중치는 그대로 읽음 |
| MorphologicalLayer가 모르는 연산이나 맞지 않는 창 개수에 메시지를 출력 | 경고를 표시하고 이전처럼 무시 | 인자를 수정 |
| `merge_closed=True`인 `RunLengthCodec.sanitize`가 입력한 RunList도 변경 | 입력한 RunList는 그대로 유지 | 반환된 RunList를 사용 |
| 에폭이 끝나면 `metric_on_epoch_end`의 결과만 화면에 남고, test 모드에서는 아무것도 남지 않음 | 기록한 모든 숫자의 평균이 남음 | 없음. 이 줄을 읽는 프로그램이 있다면 수정 |
| 에폭 결과 줄과 W&B에서 검증 결과의 이름이 `test_`로 시작함 | `valid_`로 시작함. W&B에서는 `valid_loss`, `epoch/valid_acc` 등으로 기록됨. 코드의 이름은 그대로임 | W&B 차트와, 이 줄을 읽는 프로그램 수정 |
| 파일과 파이프에 진행 막대가 기록됨 | 에폭마다 한 줄, 에폭 중에는 30초마다 한 줄이 기록됨 | 없음 |
| `run`이 step의 모든 출력을 에폭이 끝날 때까지 보관함 | 직접 만든 `metric_on_epoch_end`나 Lifecycle 애드온이 있을 때만 보관하고, 많으면 임시 파일로 옮김 | `run`이 끝난 뒤 `log_train`이나 `log_test`에서 출력을 읽었다면 `inference`를 쓰거나 `metric_on_epoch_end` 추가 |

## 0.9.0에서 0.10.0으로

NumPy 2, pandas 3, Rich 15와 새 W&B 클라이언트를 설치할 수 있습니다. NumPy 1.26과 pandas 2도 계속 동작합니다. 업그레이드할 때 pip이 새 버전을 고를 수 있으니 직접 작성한 코드도 확인하세요. 이전 버전을 유지하려면 `pip install "numpy<2" "pandas<3"`를 실행하세요.

| 0.9.0 | 0.10.0 | 해야 할 일 |
| --- | --- | --- |
| `torch.compile(model)`로 만든 모델의 파일은 이름이 `_orig_mod.`로 시작해 원래 모델에 맞지 않음 | 원래 모델의 이름으로 저장. Trainer는 컴파일 여부와 상관없이 이전 파일과 새 파일을 모두 읽음 | Trainer 없이 새 파일을 불러온다면 컴파일한 모델이 아닌 원래 모델에 불러오기 |
| `model.compile()`로 컴파일한 모델을 MultiGPUAddon이 알림 없이 컴파일하지 않고 학습 | 경고를 표시 | `torch.compile(model)`이나 torchrun 사용 |
| EncoderBase에 마스크를 주고 추론하면 PyTorch의 추론 전용 경로를 사용. 전체가 패딩인 샘플의 결과가 NaN | 학습할 때처럼 scaled dot product attention을 사용. 이런 샘플의 결과도 유한한 값. 다른 결과는 1e-6 정도까지 반올림 차이 발생 | 없음 |
| DynOPool이 채널마다 값 하나만 반환하고 아무것도 학습하지 않음. 파라미터는 `ratio` | 논문의 계산을 따르며 처음에는 길이를 절반으로 줄임. 파라미터는 `alpha`이고 `ratio`는 `1 / alpha`. 이전 파일은 경고와 함께 읽음 | 뒤따르는 레이어가 새 길이를 받을 수 있는지 확인하고 다시 학습 |
| `DynOPool` | 더 이상 권장하지 않으며, 생성할 때 경고를 표시. 1.0.0부터 사용할 수 없음 | 이름을 `DynOPool1d`로 변경. 인자와 가중치는 같음 |
| `zae doctor`가 오류로 종료됨. `zae example`로 만든 스크립트도 학습 후 오류로 끝나며, HTTPS 인증서 검증을 끔 | 둘 다 정상 동작하고 인증서를 검증 | 스크립트를 다시 생성. 내용을 복사해 썼다면 직접 작성한 코드에서 `ssl._create_unverified_context`가 있는 줄 삭제 |

## 0.8.0에서 0.9.0으로

사용법은 그대로이므로 기존 코드는 계속 동작합니다. 다만 잘못된 계산 여러 개를 바로잡아 결과가 달라집니다. 표에서 다시 학습하거나 점수를 다시 계산해야 하는 항목을 확인하세요.

### 0.9.0의 새 기능

- [DimConverter](models.md)가 기존 가중치로 새 가중치를 만들고, 변환할 수 없는 레이어를 알려 줌
- 논문 구조를 따르는 `u2net`
- SE-ResNet과 CBAM-ResNet의 `reduction`, `placement`, CBAM의 `max_pool`, `spatial_norm`
- AutoEncoder와 VAE의 출력에 쓰는 `act_layer`
- top-5 정확도를 위한 `Acc(k=5)`
- [입출력 형태와 논문 구조](architectures.md) 페이지
- PrecisionMixerAddon이 원하는 정밀도 대신 다른 정밀도를 쓰면 경고

### 달라지는 점

| 0.8.0 | 0.9.0 | 해야 할 일 |
| --- | --- | --- |
| `batch_first=True`를 주지 않은 EncoderBase와 DecoderBase가 배치 안의 서로 다른 샘플 사이에서 attention을 계산. TimeSeriesBert와 `bert_base`도 해당 | 문서대로 첫 번째 축이 배치 | `batch_first=True` 없이 학습한 모델은 다시 학습. 이전 동작을 유지하려면 `batch_first=False` 지정 |
| `bert_base(pretrained=True)`의 결과가 BERT와 다름: head가 12개가 아닌 8개, GELU가 아닌 ReLU, 무작위 pooler | Hugging Face transformers와 같은 결과 | 미세 조정을 다시 실행 |
| `unet_brain(pretrained=True)`에 무작위 bias가 남음 | 원본 모델과 같은 결과 | 없음 |
| TransformerBase가 `src_mask`를 디코더의 인코더 출력에도 적용 | 인코더에만 적용 | 필요하면 `memory_mask` 전달 |
| ConvBlock이 `kernel_size`를 무시 | 지정한 값을 사용 | 이전 크기가 필요하면 3 지정 |
| SinusoidalPositionalEncoding, RotaryPositionalEncoding, BertBase가 CUDA에서 실패 | 정상 동작 | 없음 |
| CBAM1d가 입력 텐서를 변경 | 변경하지 않음 | 없음 |
| CBAM1d와 `cbamresnet18`~`cbamresnet152`가 attention을 적용하기 전에 특징을 제곱해 부호가 사라짐 | attention만 곱함 | 다시 학습. 저장된 가중치는 불러올 수 있지만 이전 계산에 맞춰 학습된 값임 |
| DimConverter가 `bias=False`와 `1d -> 3d` 같은 단계를 무시 | 그대로 따름 | 변환된 모델의 이전 체크포인트는 [모델](models.md) 참고 |
| `giou`, `IoU`, `GIoU`가 떨어져 있거나 서로 포함하는 구간에서 틀린 값을 반환. BijectiveMetrix도 사용 | 정의대로 계산. BijectiveMetrix는 구간의 마지막 샘플까지 포함 | 기록한 점수를 다시 계산 |
| `miou`와 `mIoU`가 가장 높은 번호의 클래스를 제외하고, 라벨이 모두 0이면 nan을 반환 | 나타난 모든 클래스를 평균 | 기록한 점수를 다시 계산 |
| `loss.mse`가 float을 반환하고, `loss.GIoU`는 정수만 허용 | 기울기가 있는 텐서를 반환 | float이 필요하면 `.item()` 호출 |
| `Acc`에 점수를 넣으면 라벨이 유효한 클래스인 한 항상 정답으로 계산 | 가장 높은 점수와 비교. `Acc(k=5)`는 top-5 | 기록한 점수를 다시 계산 |
| CollateBase가 샘플이 하나인 배치에서 `y`의 배치 축을 제거 | 배치 축을 유지 | 직접 넣은 우회 코드를 제거 |
| UnifiedChunker가 반환하는 `y`와 `fn`의 개수가 틀리고, 신호 하나의 라벨을 잘라 나누며, overlap보다 길지 않은 신호를 버림 | 청크마다 하나씩 반환하고, 짧은 신호도 채워서 청크를 하나 이상 만듦 | 없음 |
| SignalScaler가 배치 전체에서 시점별로 값을 조정하고, (1, 길이) 모양의 신호는 모두 0이 됨 | 신호마다 0~1로 조정 | 다시 학습 |
| SignalFilter가 배치에 축을 하나 더 붙여 반환하고, 신호 하나일 때와 다르게 필터링 | 모양을 유지하고 신호마다 따로 필터링 | 직접 넣은 `squeeze(0)` 제거 |
| HotEncoder와 `confusion_matrix`가 라벨 -1을 마지막 클래스로 계산. `f_beta`도 `confusion_matrix`를 사용 | 경고를 띄우고, 음수 라벨을 HotEncoder는 0으로 채우며 `confusion_matrix`는 제외 | 라벨에 -1이 있었다면 기록한 점수를 다시 계산 |
| BijectiveMetrix가 이웃한 서로 다른 클래스의 구간을 합치고, 시작점이 가장 가까운 구간끼리 짝지음 | 같은 클래스의 구간만 합치고, IoU가 0.5보다 큰 구간끼리 짝지음 | 기록한 점수를 다시 계산 |
| `loss.mse`, `metrics.mse`, `rms`, `giou`가 uint8 같은 일부 정수 입력에서 틀린 값을 반환하거나 오류를 냄 | 올바르게 계산 | 이런 자료형을 썼다면 기록한 점수를 다시 계산 |
| `metrics.accuracy`가 2차원 라벨에서 열마다 값을 반환 | 값 하나를 반환 | 없음 |
| `ArcFaceLoss`와 `soft_miou`가 반정밀도에서 nan이나 무한대 기울기를 낼 수 있음 | float32로 계산 | 없음 |
| `model.half()` 뒤에 RotaryPositionalEncoding이 먼 위치를 구분하지 못함 | 위치를 float32로 계산 | 없음 |
| SE1d와 CBAM1d가 모르는 인자를 무시 | 경고를 표시 | 인자 이름 수정 |
| `CNNBase.zero_initializer`가 UNetBlock의 출력을 0으로 만들어 거의 학습되지 않음 | 지름길 연결이 없는 블록은 제외 | 없음 |
| `Trainer.get_loss_history`에 출력 등 단계의 모든 값이 포함 | 손실만 포함 | 다른 값은 `log_train`과 `log_test`에서 읽기 |
| 로더가 `spawn`이나 `forkserver`로 워커를 시작하면, SignalHandlerAddon을 쓴 학습(MultiGPUAddon과 함께 쓴 경우 포함)이 Ctrl+C 뒤에 드물게 멈추거나 오류를 냄 | 워커는 Ctrl+C를 무시하고 메인 프로세스가 워커를 종료 | 없음 |
| torchrun으로 CPU에서 MultiGPUAddon을 쓰면, 학습을 마친 프로세스가 드물게 비정상 종료 | 종료 전에 잠시 기다려 이를 방지 | 없음 |
| DDPM 예제가 학습되지 않고, 예측 노이즈가 0~1로 제한되며, 첫 예측만으로 샘플링 | 학습과 샘플링이 동작 | 다시 학습 |

## 0.7.6에서 0.8.0으로

릴리스 0.7.6에 맞춰 작성한 코드를 0.8.0으로 업그레이드할 때 달라지는 점을 정리합니다.

`train_step`과 `test_step`을 구현한 하위 클래스, `Trainer.add_on(...)`, 직접 만든 AddOnBase 클래스는 그대로 동작합니다. 아래 표의 기능을 쓰지 않는 학습 스크립트를 CPU에서 두 버전으로 실행해 비교했을 때 가중치, 최고 모델, 학습률이 모두 같았습니다.

### 바꿔야 할 수 있는 부분

| 0.7.6 | 0.8.0 | 할 일 |
| --- | --- | --- |
| Python 3.10 이상 | Python 3.11.5 이상의 3.11 또는 3.12 | Python 업그레이드 |
| PyTorch 버전 제한 없음 | PyTorch 2.13 이상 | PyTorch 업그레이드 |
| optimizer.zae와 scheduler.zae가 pickle 파일 | 안전한 텐서 파일 | 직접 만든 이전 파일은 `trainer.load_state(allow_legacy_pickle=True)`로 한 번 읽은 뒤 `trainer.save_state()` 호출 |
| NeptuneLoggerAddon | 서비스 종료로 제거 | WandBLoggerAddon이나 LifecycleAddon 사용 |
| trainer를 만들 때 W&B run이 열림 | `run`이 시작될 때 열리고 끝날 때 닫힘 | `trainer.web_logger`는 `run`이 시작된 뒤에 사용 |
| W&B에서 학습과 검증 값의 이름이 같음 | 검증 값에는 `test_`, 에포크 결과에는 `epoch/`가 앞에 붙음 | W&B 차트 수정 |
| `web_logger`의 다른 키를 무시 | ValueError 발생 | `wandb`만 전달 |
| PrecisionMixerAddon이 CPU에서 실패 | `auto`는 fp32를 쓰고 `bf16`도 사용 가능 | 없음 |
| 지원하지 않는 정밀도도 받아들임 | ValueError 발생 | `auto`를 쓰거나 대안이 포함된 목록 전달 |
| 같은 애드온을 두 번 설치할 수 있음 | AddOnError 발생 | 한 번만 설치 |
| 테스트 모드의 `run`이 `valid_loader`도 처리 | `loader`만 처리 | 로더마다 `run` 호출 |
| MultiGPUAddon의 검증 샘플이 중복되고 지표는 프로세스별로 계산됨 | 중복 없이 검증하고 전체 프로세스의 지표를 계산 | 없음 |
| MultiGPUAddon이 학습 데이터를 항상 섞음 | 로더의 `shuffle` 설정을 따름 | `shuffle=True` 지정 |
| MultiGPUAddon이 진행 상태, 로그, 지표를 돌려주지 않음 | 모델, optimizer와 함께 trainer로 다시 복사됨 | 없음 |
| MultiGPUAddon이 포트 12355를 사용 | 포트 대신 임시 파일을 사용 | `init_method` 삭제 |
| SchedulerChain이 한 단계 앞서 나가고 warm-up의 최댓값을 넘음 | 정해진 일정을 정확히 따르므로 학습률이 달라짐. 예를 들어 0.1까지 3단계 warm-up은 0.067, 0.1, 0.133 대신 0.033, 0.067, 0.1 | 결과를 다시 비교 |
| PrecisionMixerAddon이 `gradient_clip`을 무시 | 스케일을 되돌린 기울기에 적용 | 전달한 값 확인 |
| `bf16`과 `auto`가 float16으로 계산 | GPU가 지원하면 bfloat16으로 계산 | 이전 자료형이 필요하면 `fp16` 사용 |
| 파일 없이 호출한 `apply_weights()`가 현재 가중치를 그대로 둠 | 최고 성능 가중치로 되돌림 | 마지막 가중치가 필요하면 호출 삭제 |
| `weight_buffer["weight"]`에 개선될 때마다 항목이 추가됨 | 최고 성능 가중치만 보관 | 없음 |
| NaN loss가 최저 loss로 기록될 수 있음 | 기록되지 않음 | 없음 |
| CNNBase와 AutoEncoder가 `dilation`을 무시하고, BasicBlock과 Bottleneck은 이 값을 쓰면 실패 | 모든 블록에 적용. 가중치 모양은 같지만 출력이 달라짐 | 0.7.6에서 학습한 모델에는 1 전달 |
| AutoEncoder는 단계가 정확히 4개여야 하고 skip 연결은 UNetBlock에서만 동작 | 단계 수에 제한이 없고 모든 [블록](models.md)에서 동작 | 없음 |
| AutoEncoder의 bottleneck이 `groups`와 `norm_layer`를 무시 | 지정한 값을 사용 | 기본값이 아닌 설정으로 저장한 모델은 불러올 수 없으므로 다시 학습 |
| AutoEncoder의 `encoder.fc`는 출력에 영향이 없는데도 학습 대상 | 분산 학습이 실패하지 않도록 고정됨 | 인코더를 분류기로 쓰려면 먼저 `model.encoder.fc.requires_grad_(True)` 호출. 학습 대상 파라미터만 담은 이전 옵티마이저 상태를 불러올 때도 옵티마이저를 만들기 전에 호출 |
| AutoEncoder를 상속한 클래스가 `feature_vectors`로 특징을 수집 | 그대로 동작하지만 `encode`와 `decode`가 더 간단 | [모델 안내](models.md) 참고 |
| `resnet50(pretrained=True)`을 비롯한 ResNet이 최신 torchvision에서 실패하거나, bias가 무작위로 남아 torchvision과 결과가 다름 | 정상적으로 불러오고 torchvision과 결과가 같음 | 없음 |
| 데이터가 없는 에포크도 셈 | 세지 않음 | 없음 |

직접 만들지 않은 파일에는 `allow_legacy_pickle=True`를 절대 사용하지 마세요. 읽는 과정에서 코드가 실행될 수 있습니다.

### run_batch를 재정의한 경우

PrecisionMixerAddon은 이제 `run_batch`를 대체하지 않고 그 안에서 동작합니다. `super().run_batch(...)`를 호출하지 않고 `run_batch`를 재정의하면 혼합 정밀도가 적용되지 않으며, 단계 수도 직접 세어야 합니다.

가능하면 직접 작성한 부분을 `train_step`으로 옮기세요.

### 직접 만든 애드온

기존 애드온은 수정 없이 동작합니다. 다만 [AddOnSpec](../api/trainer/AddOnSpec)을 선언하기 전에는 충돌 검사를 받지 않습니다.

```python
class MyAddon(AddOnBase):
    addon_spec = AddOnSpec("my_project.my_addon")
```

이벤트에 반응하기만 한다면 [LifecycleAddon](../api/trainer/LifecycleAddon)이 더 간단합니다. 클래스를 감쌀 필요가 없고, 오류가 나도 정리 작업이 실행됩니다.

이전:

```python
class PrintLoss(AddOnBase):
    @classmethod
    def apply(cls, base_cls):
        class Printing(base_cls):
            def logging(self, step_dict):
                super().logging(step_dict)
                print(step_dict["loss"].item())

        return Printing
```

이후:

```python
class PrintLoss(LifecycleAddon):
    addon_spec = AddOnSpec("my_project.print_loss")

    def on_batch_end(self, trainer, context):
        print(context.metrics["loss"])
```

사용할 수 있는 이벤트는 [애드온 안내](addons.md)를 참고하세요.

### 0.8.0의 새 기능

- `checkpoint_every`와 `load_checkpoint`로 이어서 학습
- SignalHandlerAddon으로 Ctrl+C와 SIGTERM에서 안전하게 중단
- 애드온 조합 검사와 순서 정렬
- `scheduler` 생략 가능

다음 예제는 이 기능을 함께 사용합니다.

```{literalinclude} /examples/resumable_training.py
:language: python
```
