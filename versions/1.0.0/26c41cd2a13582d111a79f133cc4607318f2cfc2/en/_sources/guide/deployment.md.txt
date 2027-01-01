# Export to ONNX

[export_onnx](../api/deployment/export_onnx) writes a trained model to an ONNX file. The file runs with ONNX Runtime, without PyTorch and zae-engine, and from other languages than Python. Install the extra first: `pip install "zae-engine[onnx]"`.

```{versionadded} 0.10.0
```

```python
import torch
from zae_engine.deployment import export_onnx
from zae_engine.models.foundations import resnet18

model = resnet18()  # your trained model
example = torch.randn(1, 3, 224, 224)
export_onnx(model, example, "model.onnx", metadata={"mean": [0.485, 0.456, 0.406], "classes": ["cat", "dog"]})
```

Before the file is written, ONNX Runtime computes the example with one, two and more samples. If a result differs from PyTorch by more than `atol` and `rtol`, the export fails and an existing file stays. The return value is the largest difference that was found.

The model does not change. A copy of it is exported on the CPU, in evaluation mode, and without DistributedDataParallel or `torch.compile`.

## Use the file

```python
import json
import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("model.onnx")
notes = {key: json.loads(value) for key, value in session.get_modelmeta().custom_metadata_map.items()}
images = np.random.rand(8, 3, 224, 224).astype("float32")  # preprocess as in training, for example with notes["mean"]
result = session.run(["output"], {"x": images})[0]
```

- Inputs have the names of the arguments of `forward`. `session.get_inputs()` lists them with shapes and types.
- Outputs are called `output`, or `output_0`, `output_1` and so on. If the model returns a dictionary, they have the names of its keys. Choose other names with `output_names`, in the order in which the model returns them.
- `metadata` is only a description. To make a step part of the file, export it together with the model, for example `nn.Sequential(model, nn.Softmax(1))`.

## Other sizes

By default only the batch size may change. Name other axes with `dynamic_axes`, and pass further examples in `check_inputs`, because the first example does not show whether other sizes work:

```python
export_onnx(
    model, example, "any_size.onnx",
    dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}},
    check_inputs=[torch.randn(2, 3, 320, 256)],
)
```

If axis 0 of an input is not the batch size, for example of an attention mask, set `dynamic_axes` as well.

## What was checked

These models gave the same results as PyTorch on the CPU, with a difference below 1e-5 for random weights and inputs:

| Model | Other sizes than in the example |
| --- | --- |
| `resnet18`, `seresnet18`, `cbamresnet18` | Batch, height, width |
| `unet_brain`, `u2net` | Batch, height, width. For `unet_brain`, multiples of 16 |
| CNNBase, converted to 1D with DimConverter | Batch, length |
| EncoderBase, also with a padding mask | Batch, length |
| Inv1d, Inv2d, SKConv1D | Batch and size |
| DynOPool1d, DynOPool2d | Batch only. The learned size is stored for the size of the example |

- A model with random parts, such as VAE, cannot be checked. Export the part without them, for example the decoder.
- Models above 1.8 GB get a second file, `model.onnx.data`. Keep both in the same folder.
- ONNX Runtime was only tested on the CPU. It does not support every operator in float64 or bfloat16. Export `model.float()` if this fails.

## TFLite for phones and small devices

zae-engine has no TFLite export of its own. [onnx2tf](https://github.com/PINTO0309/onnx2tf) converts the ONNX file. Install it in an environment of its own, because it requires exact versions of NumPy, ONNX and others, and Python 3.12:

```bash
python3.12 -m venv tflite-env
tflite-env/bin/python -m pip install onnx2tf==2.6.9
tflite-env/bin/onnx2tf -i model.onnx -o tflite -b 1 -kat x
```

`-b 1` sets the batch size, which TFLite needs to be fixed. `-kat x` keeps the axis order of the input `x`. Without it, channels move to the end. Then compare the results in the same environment:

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

- All models of the table above were converted with fixed sizes, and differed from PyTorch by less than 1e-5 on the CPU. Phones and accelerators were not tested.
- Export the ONNX file with a fixed height, width and length. Only the batch size may be dynamic.
- Outputs with height and width may have the channels at the end. For example, `unet_brain` returns (1, height, width, 1).
- `metadata` is not copied. Keep it separately.
- Only convert your own files. onnx2tf installs an ONNX version with published vulnerabilities.
