# Inputs, outputs and published architectures

This page describes what the parts of a model expect from each other, and where the implementations differ from the papers they are named after. Read it before you compare results with a paper.

## Inputs and outputs

| Level | Is called with | Returns |
| --- | --- | --- |
| Foundation, such as [resnet18](../api/models/resnet18) | `pretrained` | A ready model with the configuration of the paper |
| Builder, such as [CNNBase](../api/models/CNNBase) | Channels, `width`, `layers`, a block class and its options | A model |
| Block, such as [BasicBlock](../api/components/BasicBlock) | `block(ch_in, ch_out, stride=..., groups=..., norm_layer=...)` | `ch_out * expansion` channels, resolution divided by `stride` |
| Layer, such as [Inv1d](../api/components/Inv1d) | Its own arguments | See the layer |

Input shapes:

| Component | Input | Output |
| --- | --- | --- |
| CNNBase, ResNet | (batch, `ch_in`, height, width) | (batch, `ch_out`), without softmax |
| AutoEncoder, `unet_brain` | (batch, `ch_in`, height, width), sizes divisible by `2 ** len(layers)` | (batch, `ch_out`, height, width) after a sigmoid, or after `act_layer` |
| NestedUNet | (batch, `in_ch`, height, width), sizes divisible by `minimum_resolution` | The result and one side output per decoder stage, all without a sigmoid |
| `u2net` | (batch, `ch_in`, height, width) of any size | The fused result and six side outputs in the resolution of the input, all without a sigmoid |
| EncoderBase | (batch, length, `d_model`) | The same shape |
| DecoderBase | Target and memory, both (batch, length, `d_model`) | The shape of the target |
| SE1d, CBAM1d, Inv1d, SKConv1D | (batch, channels, length) | (batch, channels, length), shorter with a `stride` |
| Inv2d | (batch, channels, height, width), sizes divisible by `stride` | (batch, channels, height, width), smaller with a `stride` |
| DynOPool1d | (batch, channels, length) | (batch, channels, new length). The length is learned |
| DynOPool2d | (batch, channels, height, width) | (batch, channels, new height, new width). Both are learned |

- Encoder and decoder layers are called as `layer_factory(d_model=..., nhead=..., dim_feedforward=..., dropout=...)`, with your additional arguments.
- `src_key_padding_mask` is True for padding. This is the opposite of `attention_mask` of Hugging Face tokenizers.
- Embeddings of TransformerBase are your own modules. They have to contain position information.
- For a language model or another causal model, pass `is_causal=True` to EncoderBase, `tgt_is_causal=True` to DecoderBase, or `src_is_causal` and `tgt_is_causal` to TransformerBase instead of building a mask. Without other masks, PyTorch can then use flash attention on GPUs that support it. A given mask still applies in addition.

## Checked against other implementations

With the same weights, these models give the same output as the reference. The tests use random weights and need no download.

| Model | Reference |
| --- | --- |
| `resnet18` to `resnet152` | torchvision |
| `unet_brain` | mateuszbuda/brain-segmentation-pytorch. Also checked with its published weights |
| `bert_base` | BertModel of Hugging Face transformers |
| `seresnet18` and `seresnet50` with the values of the paper | torchvision with SqueezeExcitation |
| `u2net` | An implementation of the layer tables in the tests |
| `Inv2d`, and `Inv1d` with the values of the paper | The formula of the paper, written out in the tests |
| `DynOPool1d` and `DynOPool2d` | The equations of the paper, written out in the tests, for the output, the gradient and the GMACs loss |

## Differences from the papers

| Component | Difference |
| --- | --- |
| ResNet | Bottleneck strides in the 3x3 convolution, as in torchvision ("V1.5"). The convolutions of the blocks have biases, which are zero in pretrained models |
| BasicBlock with `groups` | Only the second convolution is grouped |
| Bottleneck with `groups` | The 3x3 convolution has `ch_out * groups` channels. This is not the width of ResNeXt |
| U-Net from AutoEncoder | Convolutions are padded and normalized, so the output has the size of the input |
| SE-ResNet, CBAM-ResNet | By default, attention follows the whole residual block, and the reduction is 8. `seresnet50(reduction=16, placement="residual")` follows the paper of SE-ResNet |
| CBAM1d, CBAM-ResNet | By default, channel attention uses the average only. The paper adds the maximum: `max_pool=True`. The code of the authors also normalizes the spatial attention: `spatial_norm=True`. `cbamresnet50(reduction=16, placement="residual", max_pool=True, spatial_norm=True)` computes the same as this code. The initial weights may differ, because they were not compared |
| NestedUNet with its defaults | 65.3 million parameters instead of 44.0 million, and other channels, dilation, pooling, upsampling and side outputs. For the model of the paper, use [u2net](../api/models/u2net) |
| TransformerBase | Embeddings are not scaled by the square root of `d_model` |
| Inv1d | By default, uses maximum instead of average pooling for strides, and normalizes after the ReLU. For the paper: `pool="avg", norm_first=True`. Inv2d follows the paper |
| RotaryPositionalEncoding | Rotates its input once instead of queries and keys in every layer |
| RelativePositionalEncoding | Adds learned vectors per position, like LearnablePositionalEncoding. It does not encode distances |
| GumbelSoftMax | A softmax with a straight-through gradient, without noise and temperature |
