from functools import partial
from typing import Callable, List, Type, Union, Tuple, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from ...nn_night import blocks as blk


def expansion_of(block) -> int:
    """Ratio between the real output channels of a block and its ch_out."""
    while isinstance(block, partial):
        block = block.func
    return getattr(block, "expansion", 1)


class CNNBase(nn.Module):
    """
    Convolutional network of a stem, stages of repeated blocks, and a classifier, as in ResNet.

    Parameters
    ----------
    block : Type[nn.Module]
        Class of the blocks, such as BasicBlock or Bottleneck, or a functools.partial of one. See Notes for your own.
    ch_in : int
        Number of input channels.
    ch_out : int
        Number of outputs of the classifier.
    width : int
        Channels of the first stage. Each further stage doubles them and halves the resolution.
    layers : Sequence[int]
        Number of blocks in each stage.
    groups : int, optional
        Number of groups, passed to every block. Default is 1.
    dilation : int, optional
        Dilation, passed to every block. It widens the receptive field and keeps the strides, the output shape and
        the number of parameters. The stem is not dilated. Default is 1.
    norm_layer : Callable[..., nn.Module], optional
        Normalization layer, called with the number of channels. Default is nn.BatchNorm2d.

    Notes
    -----
    A block of your own is called as ``block(ch_in, ch_out, stride=..., groups=..., norm_layer=...)``. It returns
    ``ch_out * expansion`` channels and divides the resolution by stride. Set the class attribute ``expansion`` if it
    is not 1. ``dilation=...`` is only passed if it is not 1, so a block without this parameter then raises TypeError.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models import CNNBase
    >>> from zae_engine.nn_night import BasicBlock
    >>> model = CNNBase(BasicBlock, ch_in=1, ch_out=10, width=16, layers=[1, 1, 1, 1])
    >>> model(torch.randn(2, 1, 64, 64)).shape
    torch.Size([2, 10])
    """

    def __init__(
        self,
        block: Type[Union[blk.BasicBlock, blk.Bottleneck, nn.Module]],
        ch_in: int,
        ch_out: int,
        width: int,
        layers: Sequence[int],
        groups: int = 1,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        self.block = block
        self.ch_in = ch_in
        self.width = width
        self.ch_out = ch_out
        self.layers = layers
        self.norm_layer = norm_layer

        self.groups = groups
        self.dilation = dilation

        # make 'Stem' layer to receive input image and extract features with large kernel size as 7
        self.stem = self._make_stem(ch_in=ch_in, ch_out=width, kernel_size=7)

        # maks 'Body' layer with given 'block'. Expect that the 'block' include residual connection.
        body = []
        for i, l in enumerate(layers):
            ch_o = width * (2**i)
            ch_i = ch_o if i == 0 else ch_o * expansion_of(block) // 2
            body.append(self.make_body(blocks=[block] * l, ch_in=ch_i, ch_out=ch_o, stride=2 if i else 1))
        self.body = nn.Sequential(*body)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(width * 2 ** (len(self.layers) - 1) * expansion_of(block), ch_out)

        self.initializer()
        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        # if zero_init_residual:
        #     self.zero_initializer()

    def initializer(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def zero_initializer(self):
        for m in self.modules():
            if isinstance(m, blk.Bottleneck) and m.norm3.weight is not None:
                nn.init.constant_(m.norm3.weight, 0)  # type: ignore[arg-type]
            elif isinstance(m, blk.UNetBlock):
                continue  # without a shortcut, its output would be 0
            elif isinstance(m, blk.BasicBlock) and m.norm2.weight is not None:
                nn.init.constant_(m.norm2.weight, 0)  # type: ignore[arg-type]

    def get_output_shape(self, input_size: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Calculate the encoder's output shape based on a dummy input.

        Parameters
        ----------
        input_size : Tuple[int, int, int, int]
            The size of the input tensor (batch_size, channels, height, width).

        Returns
        -------
        Tuple[int, int, int, int]
            The shape of the encoder's output tensor.
        """
        training = {module: module.training for module in self.modules()}
        try:
            # Training mode would change the statistics of the normalization layers.
            self.eval()
            with torch.no_grad():
                parameter = next(self.parameters(), torch.empty(0))
                return self.forward(torch.zeros(input_size, device=parameter.device, dtype=parameter.dtype)).shape
        finally:
            for module, mode in training.items():
                module.training = mode

    def _make_stem(self, ch_in: int, ch_out: int, kernel_size: Union[int, tuple[int, int]]):
        conv = nn.Conv2d(ch_in, ch_out, kernel_size=kernel_size, stride=2, padding=3, bias=False)
        norm = self.norm_layer(ch_out)
        act = nn.ReLU()
        pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        return nn.Sequential(conv, norm, act, pool)

    def make_body(
        self,
        blocks: Union[List[Type[blk.BasicBlock | blk.Bottleneck]], tuple[Type[blk.BasicBlock | blk.Bottleneck]]],
        ch_in: int,
        ch_out: int,
        stride: int = 1,
    ) -> nn.Sequential:
        """Stack blocks. Only the first one uses stride. Each takes the channels that the previous one returns."""
        options = {"groups": self.groups, "norm_layer": self.norm_layer}
        if self.dilation != 1:
            options["dilation"] = self.dilation

        layers = []
        for i, block in enumerate(blocks):
            layers.append(block(ch_in, ch_out, stride=1 if i else stride, **options))
            ch_in = ch_out * expansion_of(block)

        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        stem = self.stem(x)
        feat = self.body(stem)
        pool = torch.flatten(self.pool(feat), start_dim=1)
        out = self.fc(pool)
        return out

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)
