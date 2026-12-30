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
- Outputs are called `output`, or `output_0`, `output_1` and so on. Choose other names with `output_names`.
- `metadata` is only a description. To make a step part of the file, export it together with the model, for example `nn.Sequential(model, nn.Softmax(1))`.

## Other sizes

By default only the batch size may change. Name other axes with `dynamic_axes`, and pass further examples in `check_inputs`, because the first example does not show whether other sizes work:

```python
export_onnx(
    model, example, "model.onnx",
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
- ONNX Runtime was only tested on the CPU.
