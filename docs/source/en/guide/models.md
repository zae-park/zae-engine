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

With `skip_connect=True`, each decoder stage also receives a feature of the encoder with the same resolution. For UNetBlock this is the output of the first block of a stage before pooling, as in U-Net. For other blocks it is the input of the stage. Your own block can offer the first variant with a parameter `return_feature` in its forward method, which then returns the output and the feature.

To change what happens between encoder and decoder, use `encode` and `decode`:

```python
class Shifted(AutoEncoder):
    def forward(self, x, shift):
        feature, skips = self.encode(x)
        return self.decode(self.bottleneck(feature) + shift, skips)
```

Other implemented builders include [AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), and [TransformerBase](../api/models/TransformerBase). Study their constructor and output contracts before replacing blocks. The [DimConverter](../api/models/DimConverter) is a structural conversion tool; do not assume converted weights or outputs are semantically equivalent across dimensions.

Use the [independent component tutorial](../tutorials/components) for a CPU CNN example with no Trainer.

## Verified research recipes

- [1D CNN classification](../tutorials/signal-classification): structural dimension conversion and training.
- [U-Net segmentation](../tutorials/segmentation): a foundation with pixel-level probabilities.
- [AutoEncoder reconstruction](../tutorials/reconstruction): a four-stage custom builder and paired targets.
- [Conditional VAE](../tutorials/conditional-vae): research-defined objective and latent tensor contract.
