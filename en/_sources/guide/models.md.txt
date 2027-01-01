# Model architecture and builders

A model can be selected at different levels of abstraction:

| Level | What you control | Example |
| --- | --- | --- |
| Foundation | A known architecture and its configuration | [resnet18](../api/models/resnet18) |
| Builder | Channels, widths, block types, and stage depths | [CNNBase](../api/models/CNNBase) |
| Block / layer | A smaller reusable computation | [BasicBlock](../api/components/BasicBlock), [Inv1d](../api/components/Inv1d) |

A foundation provides a starting configuration. A builder lets researchers replace architectural elements without copying the whole model. Blocks and layers can be used in ordinary torch.nn.Module code.

## Your own block

CNNBase accepts any block that is called as `block(ch_in, ch_out, stride=..., groups=..., norm_layer=...)`, returns `ch_out * expansion` channels and divides the resolution by `stride`. Set the class attribute `expansion` if it is not 1.

`dilation` widens the receptive field of every block without changing output shapes or the number of parameters. It is only passed to blocks if it is not 1. A block without this parameter then raises TypeError.

## AutoEncoder and U-Net

AutoEncoder uses the same blocks. `layers` sets the number of stages and the blocks in each. Every stage halves the resolution, so the input size should be divisible by `2 ** len(layers)`.

With `skip_connect=True`, each decoder stage also receives a feature of the encoder with the same resolution. For UNetBlock this is the output of the first block of a stage before pooling, as in U-Net. For other blocks it is the input of the stage. Your own block uses the first variant if it has a layer named `relu2`, which must come before downsampling. Otherwise the second is used.

The output passes a sigmoid. Choose another activation with `act_layer`: `nn.Identity` for logits, noise or signals without limits, and `functools.partial(nn.Softmax, dim=1)` for class probabilities. VAE has the same option.

To change what happens between encoder and decoder, use `encode` and `decode`:

```python
class Shifted(AutoEncoder):
    def forward(self, x, shift):
        feature, skips = self.encode(x)
        return self.decode(self.bottleneck(feature) + shift, skips)
```

Other implemented builders include [AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), and [TransformerBase](../api/models/TransformerBase). Their input and output shapes, and differences from the papers, are listed in [inputs, outputs and published architectures](architectures.md).

Use the [independent component tutorial](../tutorials/components) for a CPU CNN example with no Trainer.

## Options that follow a paper

The defaults of older models stay the same, so that saved weights remain valid. Ask for the published variant explicitly:

```python
from zae_engine.models.foundations import seresnet50, u2net

model = seresnet50(reduction=16, placement="residual")  # attention before the shortcut
result, *sides = u2net()(images)  # logits of the fused output and six side outputs
```

- `cbamresnet18` to `cbamresnet152`, `se_injection` and `cbam_injection` have the same options. CBAM also has `max_pool` for the channel attention of the paper, and `spatial_norm` for the normalization in the code of the authors. Weights of one placement do not load into the other.
- In your own model, assign any module to `block.attention` of BasicBlock or Bottleneck. It is applied before the shortcut is added.
- Train `u2net` with the sum of `binary_cross_entropy_with_logits` over all seven outputs. There are no pretrained weights.

```{versionadded} 0.9.0
`act_layer`, `reduction`, `placement`, `max_pool`, `spatial_norm` and `u2net`.
```

## Learning the size of feature maps

[DynOPool2d](../api/components/DynOPool2d) replaces a pooling layer and learns its output height and width. [DynOPool1d](../api/components/DynOPool1d) does the same for signals. Without a limit the sizes may grow, so the paper adds the number of operations to the loss:

```python
from zae_engine.nn_night import DynOPool2d

first, second = DynOPool2d(), DynOPool2d()  # both start with half the size
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), first,
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), second,
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10),
)
sizes = [first.alpha, second.alpha]
weights = [p for name, p in model.named_parameters() if not name.endswith("alpha")]
optimizer = torch.optim.SGD([{"params": weights}, {"params": sizes, "lr": 0.01}], lr=0.1)

loss = nn.functional.cross_entropy(model(images), labels)
# Multiplications of each following convolution: kernel size * channels in * channels out * positions
gmacs = (3 * 3 * 16 * 32 * first.positions() + 3 * 3 * 32 * 64 * second.positions()) / 1e9
loss = loss + 0.1 * gmacs
```

- The output size may change after any update. Use layers that accept any size after it, such as convolutions and global pooling.
- Give `alpha` a lower learning rate than the weights. If it is no longer positive, the layer raises an error.
- To replace a convolution with a stride, use a convolution without stride, then the activation, then DynOPool2d. Branches that are added later must share one DynOPool2d.
- `print(model)` shows the current ratios.

```{versionadded} 0.10.0
DynOPool1d and DynOPool2d.
```

```{versionremoved} 1.0.0
DynOPool, the former name of DynOPool1d. See the [migration guide](migration.md).
```

## Converting between 1D, 2D and 3D

[DimConverter](../api/models/DimConverter) returns a copy of a model whose layers have another number of spatial dimensions. A converted model is not equivalent to the original one, whatever its weights are. Validate or train it for its new task.

```python
from zae_engine.models.converter import DimConverter
from zae_engine.models.foundations import resnet18

converter = DimConverter(resnet18())
new = converter.convert("2d -> 1d")                    # structure only
derived = converter.convert("2d -> 1d", weights="sum")  # weights from the 2D kernels
```

| weights | Direction | Kernels of converted layers |
| --- | --- | --- |
| None (default) | Both | New random weights |
| "sum" | Fewer dimensions | Sum over the removed axis |
| "inflate" | More dimensions | Repeated along the new axis, divided by its size |
| "center" | Both | Middle of the removed axis, or zeros except in the middle of the new one |
| Function | Both | `policy(weight, shape)` returns a tensor of the new shape |

- The policies also copy biases and normalization values. Layers that need no conversion, such as Linear, always keep their weights.
- The type of a layer decides, not its input. A BatchNorm1d after a Linear layer stays as it is with `2d -> 1d`, but `1d -> 2d` replaces it with BatchNorm2d, which then fails. Restore such layers after the conversion.
- Operations in `forward` stay as they are. `u2net` and NestedUNet with `original=True` resize feature maps with bilinear interpolation, so they cannot run in 1d.
- `axis` selects the spatial axis that is removed or added. The default is the last one. Use `axis=0` to add time before height and width.
- Layers that depend on the number of dimensions but cannot be converted stay unchanged. A warning names them, and `converter.unsupported` holds the reasons. `strict=True` raises an error instead.
- Operations inside of `forward`, such as `x.mean((2, 3))`, cannot be detected. Run the converted model once.
- Create the optimizer after the conversion.

```{versionchanged} 0.9.0
Weight policies, `axis`, `strict` and the warning are new. Convolutions without bias stay without bias, `1d -> 3d` and `3d -> 1d` convert both steps, and only layers of the first dimension in the pattern change. Before, a converted CNNBase had an additional `stem.0.bias`. To load such a checkpoint, first set `model.stem[0].bias = torch.nn.Parameter(torch.zeros(model.stem[0].out_channels))`.
```

## Verified research recipes

- [1D CNN classification](../tutorials/signal-classification): structural dimension conversion and training.
- [U-Net segmentation](../tutorials/segmentation): a foundation with pixel-level probabilities.
- [AutoEncoder reconstruction](../tutorials/reconstruction): a four-stage custom builder and paired targets.
- [Conditional VAE](../tutorials/conditional-vae): research-defined objective and latent tensor contract.
