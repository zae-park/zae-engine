import warnings

import torch
import torch.nn as nn

from torch.nn.common_types import _size_1_t


def _warn_unused(name: str, args: tuple, kwargs: dict) -> None:
    if args or kwargs:
        unused = ", ".join([*map(repr, args), *kwargs])
        warnings.warn(f"{name} ignores unknown arguments: {unused}", stacklevel=3)


class SE1d(nn.Module):
    """
    Squeeze and Excitation module for 1D inputs.

    This module implements the Squeeze and Excitation (SE) block.

    Parameters
    ----------
    ch_in : int
        The channel-wise dimension of the input tensor.
    reduction : int, optional
        The reduction ratio for the SE block. Default is 8. Must be a divisor of ch_in.
    bias : bool, optional
        Whether to use bias in the fully connected layers. Default is False.
    max_pool : bool, optional
        If True, the same fully connected layers also process the maximum of each channel, and both results are added
        before the sigmoid, as in the channel attention of CBAM. It has no parameters. Default is False.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.nn_night import SE1d
    >>> SE1d(16)(torch.randn(2, 16, 100)).shape
    torch.Size([2, 16, 100])

    References
    ----------
    .. [1] Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks.
           In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
           https://arxiv.org/abs/1709.01507
    """

    def __init__(self, ch_in: int, reduction: int = 8, bias: bool = False, *args, max_pool: bool = False, **kwargs):
        super(SE1d, self).__init__()
        _warn_unused("SE1d", args, kwargs)
        self.reduction = reduction
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        assert ch_in % reduction == 0, f"reduction ({reduction}) must be a divisor of ch_in ({ch_in})."
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1) if max_pool else None
        self.fc = nn.Conv1d(ch_in, ch_in // reduction, kernel_size=(1,), bias=bias)
        self.fc2 = nn.Conv1d(ch_in // reduction, ch_in, kernel_size=(1,), bias=bias)

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "max_pool"):  # pickled by release 0.8.0
            self.max_pool = None

    def channel_wise(self, x):
        vec = self.fc2(self.relu(self.fc(self.pool(x))))
        if self.max_pool is not None:
            vec = vec + self.fc2(self.relu(self.fc(self.max_pool(x))))
        return self.sigmoid(vec)

    def forward(self, x):
        return x * self.channel_wise(x)


class CBAM1d(nn.Module):
    """
    Convolutional Block Attention Module for 1D inputs.

    This module implements the Convolutional Block Attention Module (CBAM).

    Parameters
    ----------
    ch_in : int
        The channel-wise dimension of the input tensor.
    kernel_size : _size_1_t, optional
        The kernel size for the convolutional layer. Default is 7.
    reduction : int, optional
        The reduction ratio for the SE block. Default is 8. Must be a divisor of ch_in.
    bias : bool, optional
        Whether to use bias in the convolutional and fully connected layers. Default is False.
    conv_pool : bool, optional
        If True, use convolutional pooling for the spatial attention mechanism. Default is False.
    max_pool : bool, optional
        If True, the channel attention uses the maximum as well as the average, as in the paper. It has no parameters.
        The spatial attention always uses both. Default is False.
    spatial_norm : bool, optional
        If True, batch normalization follows the convolution of the spatial attention, which then has no bias, as in
        the code of the authors. Default is False.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.nn_night import CBAM1d
    >>> CBAM1d(16, max_pool=True, spatial_norm=True)(torch.randn(2, 16, 100)).shape  # as in the paper
    torch.Size([2, 16, 100])

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """

    def __init__(
        self,
        ch_in: int,
        kernel_size: _size_1_t = 7,
        reduction: int = 8,
        bias: bool = False,
        conv_pool: bool = False,
        *args,
        max_pool: bool = False,
        spatial_norm: bool = False,
        **kwargs,
    ):
        super(CBAM1d, self).__init__()
        _warn_unused("CBAM1d", args, kwargs)
        self.kernel_size = kernel_size
        self.conv_pool = conv_pool

        self.se_module = SE1d(ch_in=ch_in, reduction=reduction, bias=bias, max_pool=max_pool)

        self.sigmoid = nn.Sigmoid()
        self.ch_pool = nn.Conv1d(
            in_channels=ch_in if conv_pool else 2,
            out_channels=1,
            kernel_size=kernel_size,
            bias=bias and not spatial_norm,
            padding=(kernel_size - 1) // 2,
        )
        self.norm = nn.BatchNorm1d(1, momentum=0.01) if spatial_norm else None

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "norm"):  # pickled by release 0.8.0
            self.norm = None

    def spatial_wise(self, x: torch.Tensor):
        if self.conv_pool:
            attn_map = self.ch_pool(x)
        else:
            max_map = torch.max(x, dim=1, keepdim=True)[0]
            avg_map = torch.mean(x, dim=1, keepdim=True)
            attn_map = self.ch_pool(torch.cat((max_map, avg_map), dim=1))

        if self.norm is not None:
            attn_map = self.norm(attn_map)
        return self.sigmoid(attn_map)

    def forward(self, x):
        x = self.se_module(x)
        return x * self.spatial_wise(x)
