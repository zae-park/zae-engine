# Model architecture and builders

A model can be selected at different levels of abstraction:

| Level | What you control | Example |
| --- | --- | --- |
| Foundation | A known architecture and its configuration | [resnet18](../api/models/resnet18) |
| Builder | Channels, widths, block types, and stage depths | [CNNBase](../api/models/CNNBase) |
| Block / layer | A smaller reusable computation | [BasicBlock](../api/components/BasicBlock), [Inv1d](../api/components/Inv1d) |

A foundation provides a starting configuration. A builder lets researchers replace architectural elements without copying the whole model. Blocks and layers can be used in ordinary torch.nn.Module code.

Other implemented builders include [AutoEncoder](../api/models/AutoEncoder), [VAE](../api/models/VAE), and [TransformerBase](../api/models/TransformerBase). Study their constructor and output contracts before replacing blocks. The [DimConverter](../api/models/DimConverter) is a structural conversion tool; do not assume converted weights or outputs are semantically equivalent across dimensions.

Use the [independent component tutorial](../tutorials/components) for a CPU CNN example with no Trainer.

## Verified research recipes

- [1D CNN classification](../tutorials/signal-classification): structural dimension conversion and training.
- [U-Net segmentation](../tutorials/segmentation): a foundation with pixel-level probabilities.
- [AutoEncoder reconstruction](../tutorials/reconstruction): a four-stage custom builder and paired targets.
- [Conditional VAE](../tutorials/conditional-vae): research-defined objective and latent tensor contract.
