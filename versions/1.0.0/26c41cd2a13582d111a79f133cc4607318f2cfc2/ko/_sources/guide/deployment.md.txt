# ONNX로 내보내기

[export_onnx](../api/deployment/export_onnx)는 학습한 모델을 ONNX 파일로 저장합니다. 이 파일은 PyTorch와 zae-engine 없이 ONNX Runtime으로 실행할 수 있고, Python이 아닌 언어에서도 쓸 수 있습니다. 먼저 추가 옵션을 설치하세요: `pip install "zae-engine[onnx]"`.

```{versionadded} 0.10.0
```

```python
import torch
from zae_engine.deployment import export_onnx
from zae_engine.models.foundations import resnet18

model = resnet18()  # 학습한 모델
example = torch.randn(1, 3, 224, 224)
export_onnx(model, example, "model.onnx", metadata={"mean": [0.485, 0.456, 0.406], "classes": ["cat", "dog"]})
```

파일을 저장하기 전에 ONNX Runtime으로 배치 크기를 바꿔 가며 예시 입력을 계산합니다. 결과가 PyTorch와 `atol`, `rtol`보다 크게 다르면 내보내기가 실패하고 기존 파일은 그대로 남습니다. 반환값은 확인된 가장 큰 차이입니다.

원래 모델은 바뀌지 않습니다. 복사본을 CPU에서 평가 모드로 내보내며, DistributedDataParallel과 `torch.compile`은 제거합니다.

## 파일 사용하기

```python
import json
import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("model.onnx")
notes = {key: json.loads(value) for key, value in session.get_modelmeta().custom_metadata_map.items()}
images = np.random.rand(8, 3, 224, 224).astype("float32")  # 학습할 때처럼 전처리. 예: notes["mean"] 사용
result = session.run(["output"], {"x": images})[0]
```

- 입력 이름은 `forward`의 인자 이름과 같습니다. `session.get_inputs()`로 이름, 형태, 자료형을 확인할 수 있습니다.
- 출력 이름은 `output`이며, 여러 개이면 `output_0`, `output_1` 순서입니다. 모델이 딕셔너리를 반환하면 그 키가 이름이 됩니다. `output_names`로 바꿀 수 있으며, 모델이 반환하는 순서대로 적습니다.
- `metadata`는 설명일 뿐 계산에 쓰이지 않습니다. 처리 과정을 파일에 넣으려면 `nn.Sequential(model, nn.Softmax(1))`처럼 모델과 함께 내보내세요.

## 다른 크기의 입력

기본적으로 배치 크기만 바꿀 수 있습니다. 다른 축은 `dynamic_axes`에 이름을 지정하세요. 첫 번째 예시만으로는 다른 크기에서 동작하는지 알 수 없으므로 `check_inputs`에 다른 예시도 전달하세요.

```python
export_onnx(
    model, example, "any_size.onnx",
    dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}},
    check_inputs=[torch.randn(2, 3, 320, 256)],
)
```

어텐션 마스크처럼 0번 축이 배치 크기가 아닌 입력이 있을 때도 `dynamic_axes`를 지정하세요.

## 확인한 모델

아래 모델은 CPU에서 PyTorch와 결과가 같았습니다. 무작위 가중치와 입력을 사용했고 차이는 1e-5 미만입니다.

| 모델 | 예시와 다르게 쓸 수 있는 크기 |
| --- | --- |
| `resnet18`, `seresnet18`, `cbamresnet18` | 배치, 높이, 너비 |
| `unet_brain`, `u2net` | 배치, 높이, 너비. `unet_brain`은 16의 배수 |
| DimConverter로 1D로 바꾼 CNNBase | 배치, 길이 |
| EncoderBase, 패딩 마스크 포함 | 배치, 길이 |
| Inv1d, Inv2d, SKConv1D | 배치와 크기 |
| DynOPool1d, DynOPool2d | 배치만. 예시 입력의 크기에 맞춰 학습된 출력 크기를 저장 |

- VAE처럼 무작위 계산이 들어 있는 모델은 결과를 비교할 수 없습니다. 디코더처럼 무작위가 아닌 부분만 내보내세요.
- 1.8GB보다 큰 모델은 `model.onnx.data` 파일이 하나 더 생깁니다. 두 파일을 같은 폴더에 두세요.
- ONNX Runtime은 CPU에서만 시험했습니다. ONNX Runtime은 float64와 bfloat16에서 일부 연산을 지원하지 않습니다. 이 때문에 실패하면 `model.float()`를 내보내세요.

## 휴대폰과 소형 기기를 위한 TFLite

zae-engine에는 TFLite로 직접 내보내는 기능이 없습니다. [onnx2tf](https://github.com/PINTO0309/onnx2tf)로 ONNX 파일을 변환하세요. onnx2tf는 NumPy, ONNX 등의 버전을 하나로 고정하고 Python 3.12가 필요하므로 별도 환경에 설치해야 합니다.

```bash
python3.12 -m venv tflite-env
tflite-env/bin/python -m pip install onnx2tf==2.6.9
tflite-env/bin/onnx2tf -i model.onnx -o tflite -b 1 -kat x
```

TFLite에는 고정된 배치 크기가 필요하므로 `-b 1`로 지정합니다. `-kat x`는 입력 `x`의 축 순서를 유지합니다. 지정하지 않으면 채널이 맨 뒤로 이동합니다. 변환한 뒤 같은 환경에서 결과를 비교하세요.

```python
import numpy as np
import onnxruntime
from ai_edge_litert.interpreter import Interpreter

x = np.random.rand(1, 3, 224, 224).astype("float32")
expected = onnxruntime.InferenceSession("model.onnx").run(None, {"x": x})[0]
interpreter = Interpreter("tflite/model_float32.tflite")
interpreter.allocate_tensors()
interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x)
interpreter.invoke()
found = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
print(found.shape, expected.shape, np.abs(found - expected).max())
```

- 위 표의 모델은 모두 고정된 크기로 변환되었고, CPU에서 PyTorch와의 차이는 1e-5 미만입니다. 휴대폰이나 가속기에서는 시험하지 않았습니다.
- ONNX 파일은 높이, 너비, 길이를 고정해서 내보내세요. 배치 크기만 바꿀 수 있는 상태여야 합니다.
- 높이와 너비가 있는 출력은 채널이 맨 뒤로 갈 수 있습니다. 예를 들어 `unet_brain`은 (1, 높이, 너비, 1)을 반환합니다.
- `metadata`는 복사되지 않으므로 따로 보관하세요.
- 직접 만든 파일만 변환하세요. onnx2tf는 알려진 취약점이 있는 버전의 ONNX를 설치합니다.
