import warnings
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DynOPool(nn.Module):
    """Resize an input by a learned factor per axis. Subclasses set the number of axes."""

    dims: int
    # Output sizes that export_onnx collects with a normal call. While a model is exported, `alpha` has no value.
    _known_sizes: Optional[Dict[Tuple[int, ...], Tuple[int, ...]]] = None

    def __init__(self, ratio: Union[float, Sequence[float]] = 0.5):
        super().__init__()
        ratios = (ratio,) * self.dims if isinstance(ratio, (int, float)) else tuple(ratio)
        if len(ratios) != self.dims or min(ratios) <= 0:
            raise ValueError(f"ratio must be a positive number, or {self.dims} of them, not {ratio}.")
        self.alpha = nn.Parameter(1 / torch.tensor(ratios, dtype=torch.float32))
        self.input_size: Tuple[int, ...] = ()

    @property
    def ratio(self) -> torch.Tensor:
        """The current factors between input and output size, ``1 / alpha``."""
        return 1 / self.alpha

    def output_size(self, input_size: Sequence[int]) -> torch.Tensor:
        """
        Return the rounded output size for an input size.

        The gradient passes the rounding unchanged. The size is at least 2, as in the paper.
        """
        # Half precision cannot count beyond 2048.
        alpha = self.alpha.to(torch.promote_types(self.alpha.dtype, torch.float32))
        if not (alpha > 0).all():
            raise ValueError(f"alpha must stay positive, but is {alpha.tolist()}. Use a lower learning rate for it.")
        exact = (alpha.new_tensor(input_size) / alpha).clamp(min=1.5)
        return exact + (exact.round() - exact).detach()

    def positions(self) -> torch.Tensor:
        """
        Return the number of output positions of the last call, with a gradient for `alpha`.

        Multiply it by the operations per position of the following layers to get the GMACs loss of the paper.
        """
        if not self.input_size:
            raise RuntimeError("Call the layer before positions().")
        return self.output_size(self.input_size).prod()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Resize the input.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (batch, channels, length) for DynOPool1d or (batch, channels, height, width) for DynOPool2d.

        Returns
        -------
        torch.Tensor
            The resized input.
        """
        if x.ndim != self.dims + 2:
            raise ValueError(f"Expected an input with {self.dims + 2} axes, not {x.ndim}.")
        if torch.compiler.is_exporting():
            counts = self._exported_size(tuple(x.shape[2:]))
            sizes = torch.tensor(counts, dtype=torch.float32)
        else:
            self.input_size = tuple(x.shape[2:])
            sizes = self.output_size(self.input_size)
            counts = tuple(int(size) for size in sizes)
            if self._known_sizes is not None:
                self._known_sizes[self.input_size] = counts
        out = x
        for axis, (count, size) in enumerate(zip(counts, sizes), 2):
            out = self._sample(out, axis, count, size)
        pool = F.max_pool1d if self.dims == 1 else F.max_pool2d
        return pool(out, 2).to(x.dtype)

    def _exported_size(self, input_size: Sequence[int]) -> Tuple[int, ...]:
        if not all(type(size) is int for size in input_size):
            raise ValueError(f"{type(self).__name__} can only be exported with a fixed input size.")
        if input_size not in (self._known_sizes or {}):
            raise RuntimeError(f"Use zae_engine.deployment.export_onnx to export {type(self).__name__}.")
        return self._known_sizes[input_size]

    @staticmethod
    def _sample(x: torch.Tensor, axis: int, count: int, size: torch.Tensor) -> torch.Tensor:
        """Interpolate two points per output cell, at a quarter of its size from the center."""
        length = x.shape[axis]
        # Positions are fractions of integers. Points often lie exactly on a pixel, for example with a ratio of 0.5.
        # With rounded positions, the device would decide between the slopes on both sides of the pixel.
        sign = torch.tensor([-1, 1], device=x.device).repeat(count)
        cell = torch.arange(count, device=x.device).repeat_interleave(2)
        above, below = (4 * cell + 2 + sign) * length - 2 * count, 4 * count
        inside = (above >= 0) & (above <= (length - 1) * below)
        above = above.clamp(0, (length - 1) * below)
        left = above // below
        right = (left + 1).clamp(max=length - 1)
        # Only the distance from the center has a gradient for the size, as in figure 3 of the paper.
        distance = sign * inside * length / (4 * size)
        weight = (above % below).to(size.dtype) / below + distance - distance.detach()
        weight = weight.view(-1, *(1,) * (x.ndim - axis - 1))
        start, end = x.index_select(axis, left), x.index_select(axis, right)
        return start * (1 - weight) + end * weight

    def extra_repr(self) -> str:
        return f"ratio={[round(r, 4) for r in self.ratio.tolist()]}"


class DynOPool1d(_DynOPool):
    """
    Pooling with a learned output size for signals, DynOPool [1]_.

    Every output position is the maximum of two points in its cell, interpolated from the input. The factor between
    input and output size is learned, so the layer can also enlarge its input. The output size may therefore change in
    training. Use layers after it that accept any size, such as convolutions and global pooling.

    .. versionadded:: 0.10.0

    Parameters
    ----------
    ratio : float or sequence of float
        Initial factor between input and output size. Default: 0.5, as in the paper

    Attributes
    ----------
    alpha : nn.Parameter
        Inverse of the ratio, which is learned because its gradient is more stable. The authors use a lower learning
        rate for it than for the weights.

    Examples
    --------
    >>> import torch
    >>> DynOPool1d()(torch.randn(4, 16, 100)).shape
    torch.Size([4, 16, 50])

    References
    ----------
    .. [1] Jang, Dong-Hwan, et al. "Pooling Revisited: Your Receptive Field is Suboptimal." CVPR 2022.
           https://arxiv.org/abs/2205.15254
    """

    dims = 1

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Files of DynOPool from before 0.10.0 hold `ratio`, which was never trained.
        if state_dict.pop(prefix + "ratio", None) is not None:
            state_dict.setdefault(prefix + "alpha", self.alpha.detach().clone())
            warnings.warn("DynOPool computed something else before 0.10.0. Train this model again.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class DynOPool(DynOPool1d):
    """
    The former name of DynOPool1d.

    .. deprecated:: 0.10.0
       Use DynOPool1d, which has the same arguments and weights. This name will be removed in 1.0.0.

    .. versionchanged:: 0.10.0
       Computes the method of the paper. Before, it returned a single value per channel and learned nothing.
       The learned parameter is `alpha`, and `ratio` is ``1 / alpha``.
    """

    def __init__(self, ratio: Union[float, Sequence[float]] = 0.5):
        # FutureWarning, because Python hides DeprecationWarning from most users.
        message = "DynOPool is deprecated and will be removed in zae-engine 1.0.0. Use DynOPool1d instead."
        warnings.warn(message, FutureWarning, stacklevel=2)
        super().__init__(ratio)


class DynOPool2d(_DynOPool):
    """
    Pooling with a learned output size for images, DynOPool [1]_.

    Every output position is the maximum of four points in its cell, interpolated from the input. The factors between
    input and output size are learned for height and width, so the layer can also enlarge its input. The output size
    may therefore change in training. Use layers after it that accept any size, such as convolutions and global
    pooling.

    .. versionadded:: 0.10.0

    Parameters
    ----------
    ratio : float or sequence of float
        Initial factor between input and output size, or one each for height and width. Default: 0.5, as in the paper

    Attributes
    ----------
    alpha : nn.Parameter
        Inverse of the ratios, which is learned because its gradient is more stable. The authors use a lower learning
        rate for it than for the weights.

    Examples
    --------
    >>> import torch
    >>> DynOPool2d((0.5, 0.75))(torch.randn(4, 16, 32, 32)).shape
    torch.Size([4, 16, 16, 24])

    References
    ----------
    .. [1] Jang, Dong-Hwan, et al. "Pooling Revisited: Your Receptive Field is Suboptimal." CVPR 2022.
           https://arxiv.org/abs/2205.15254
    """

    dims = 2
