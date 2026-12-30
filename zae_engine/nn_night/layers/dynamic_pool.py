import warnings
from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DynOPool(nn.Module):
    """Resize an input by a learned factor per axis. Subclasses set the number of axes."""

    dims: int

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
            Input of shape (batch, channels, length) for DynOPool or (batch, channels, height, width) for DynOPool2d.

        Returns
        -------
        torch.Tensor
            The resized input.
        """
        if x.ndim != self.dims + 2:
            raise ValueError(f"Expected an input with {self.dims + 2} axes, not {x.ndim}.")
        self.input_size = tuple(x.shape[2:])
        axes = []
        for size in self.output_size(self.input_size):
            # Two points per cell at a quarter of its size from the center. Only this distance has a gradient.
            fixed = size.detach()
            center = (2 * torch.arange(int(fixed), device=x.device, dtype=size.dtype) + 1) / fixed - 1
            axes.append((center[:, None] + torch.stack((-0.5 / size, 0.5 / size))).flatten())
        if self.dims == 1:
            x = x.unsqueeze(2)
            axes.insert(0, axes[0].new_zeros(1))
        rows, columns = torch.meshgrid(*axes, indexing="ij")
        grid = torch.stack((columns, rows), -1).expand(len(x), -1, -1, -1)
        dtype = torch.promote_types(x.dtype, grid.dtype)
        points = F.grid_sample(x.to(dtype), grid.to(dtype), padding_mode="border", align_corners=False).to(x.dtype)
        out = F.max_pool2d(points, (1, 2) if self.dims == 1 else 2)
        return out.squeeze(2) if self.dims == 1 else out

    def extra_repr(self) -> str:
        return f"ratio={[round(r, 4) for r in self.ratio.tolist()]}"


class DynOPool(_DynOPool):
    """
    Pooling with a learned output size for signals, DynOPool [1]_.

    Every output position is the maximum of two points in its cell, interpolated from the input. The factor between
    input and output size is learned, so the layer can also enlarge its input. The output size may therefore change in
    training. Use layers after it that accept any size, such as convolutions and global pooling.

    .. versionchanged:: 0.10.0
       Computes the method of the paper. Before, it returned a single value per channel and learned nothing.
       The learned parameter is `alpha`, and `ratio` is ``1 / alpha``.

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
    >>> DynOPool()(torch.randn(4, 16, 100)).shape
    torch.Size([4, 16, 50])

    References
    ----------
    .. [1] Jang, Dong-Hwan, et al. "Pooling Revisited: Your Receptive Field is Suboptimal." CVPR 2022.
           https://arxiv.org/abs/2205.15254
    """

    dims = 1

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Files from before 0.10.0 hold `ratio`, which was never trained.
        if state_dict.pop(prefix + "ratio", None) is not None:
            state_dict.setdefault(prefix + "alpha", self.alpha.detach().clone())
            warnings.warn("DynOPool computed something else before 0.10.0. Train this model again.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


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
