import torch
import torch.nn as nn
import torch.nn.functional as F


class Inv1d(nn.Module):
    """The involution layer for 1D input [1]_.

    A small network computes a kernel for every position. The channels of a group share the kernel.
    The defaults differ from the paper. For its computation, use ``pool="avg"`` and ``norm_first=True``.

    Parameters
    ----------
    ch : int
        Number of channels of the input and the output.
    num_groups : int
        Number of groups, which each have their own kernels. Must divide `ch`.
    kernel_size : int
        Size of the kernels. Use an odd number.
    stride : int
        Step between output positions. Must divide the length of the input.
    reduction_ratio : int
        The network that computes the kernels has ``ch // reduction_ratio`` hidden channels.
    pool : str
        "max" or "avg". How the input of this network is made shorter if `stride` is above 1. Default: "max"

        .. versionadded:: 0.10.0
    norm_first : bool
        Whether BatchNorm comes before ReLU in this network, and not after it. Default: False

        .. versionadded:: 0.10.0

    Examples
    --------
    >>> import torch
    >>> from zae_engine.nn_night import Inv1d
    >>> Inv1d(32, num_groups=2, kernel_size=7, stride=2, reduction_ratio=4)(torch.randn(4, 32, 100)).shape
    torch.Size([4, 32, 50])

    References
    ----------
    .. [1]  Li, Duo, et al.
            "Involution: Inverting the inherence of convolution for visual recognition."
            Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 2021.
    """

    def __init__(
        self,
        ch: int,
        num_groups: int,
        kernel_size: int,
        stride: int,
        reduction_ratio: int,
        pool: str = "max",
        norm_first: bool = False,
    ):
        super(Inv1d, self).__init__()
        if pool not in ("max", "avg"):
            raise ValueError(f"pool must be 'max' or 'avg', not {pool!r}.")
        self.ch = ch
        self.num_groups = num_groups
        self.group = ch // num_groups
        self.kernel_size = kernel_size
        self.stride = stride
        self.reduction_ratio = reduction_ratio
        self.pool = pool
        self.norm_first = norm_first

        self.k_gen = self.kernel_generator()
        self.unfold = nn.Unfold(kernel_size=(1, kernel_size), padding=(0, (kernel_size - 1) // 2), stride=(1, stride))

        assert ch % num_groups == 0

    def kernel_generator(self):
        hidden = self.ch // self.reduction_ratio
        # BatchNorm directly after it would remove a bias.
        conv1 = nn.Conv1d(self.ch, hidden, kernel_size=(1,), bias=not self.norm_first)
        conv2 = nn.Conv1d(hidden, self.kernel_size * self.num_groups, kernel_size=(1,))
        between = [nn.ReLU(), nn.BatchNorm1d(hidden)]
        if self.norm_first:
            between.reverse()
        return nn.Sequential(conv1, *between, conv2)

    def forward(self, x):
        b, ch, dim = x.shape
        assert ch == self.ch
        assert dim % self.stride == 0
        out_dim = dim // self.stride
        unfolded = self.unfold(x.unsqueeze(2))
        unfolded = unfolded.view(b, self.num_groups, self.group, self.kernel_size, out_dim)
        pooled = (F.adaptive_avg_pool1d if self.pool == "avg" else F.adaptive_max_pool1d)(x, out_dim)
        kernel = self.k_gen(pooled).view(b, self.num_groups, self.kernel_size, out_dim).unsqueeze(2)
        out = kernel * unfolded
        return out.sum(dim=3).view(b, ch, out_dim)


class Inv2d(nn.Module):
    """The involution layer for images [1]_.

    A small network computes a kernel for every position. The channels of a group share the kernel.

    .. versionadded:: 0.10.0

    Parameters
    ----------
    ch : int
        Number of channels of the input and the output.
    num_groups : int
        Number of groups, which each have their own kernels. Must divide `ch`. The authors use ``ch // 16``.
    kernel_size : int
        Height and width of the kernels, an odd number. Default: 7
    stride : int
        Step between output positions. Must divide the height and width of the input. Default: 1
    reduction_ratio : int
        The network that computes the kernels has ``ch // reduction_ratio`` hidden channels. Default: 4

    Examples
    --------
    >>> import torch
    >>> from zae_engine.nn_night import Inv2d
    >>> Inv2d(32, num_groups=2, stride=2)(torch.randn(4, 32, 16, 16)).shape
    torch.Size([4, 32, 8, 8])

    References
    ----------
    .. [1]  Li, Duo, et al.
            "Involution: Inverting the inherence of convolution for visual recognition."
            Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 2021.
    """

    def __init__(self, ch: int, num_groups: int, kernel_size: int = 7, stride: int = 1, reduction_ratio: int = 4):
        super().__init__()
        if ch % num_groups:
            raise ValueError(f"num_groups ({num_groups}) must divide ch ({ch}).")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, not {kernel_size}.")
        if ch < reduction_ratio:
            raise ValueError(f"reduction_ratio ({reduction_ratio}) must not exceed ch ({ch}).")
        self.ch = ch
        self.num_groups = num_groups
        self.stride = stride
        hidden = ch // reduction_ratio
        self.pool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()
        self.k_gen = nn.Sequential(
            nn.Conv2d(ch, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.Conv2d(hidden, kernel_size**2 * num_groups, 1),
        )
        self.unfold = nn.Unfold(kernel_size, padding=kernel_size // 2, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, ch, height, width = x.shape
        if ch != self.ch:
            raise ValueError(f"Expected {self.ch} channels, not {ch}.")
        if height % self.stride or width % self.stride:
            raise ValueError(f"stride ({self.stride}) must divide the size of the input ({height}, {width}).")
        height, width = height // self.stride, width // self.stride
        kernel = self.k_gen(self.pool(x)).view(b, self.num_groups, 1, -1, height, width)
        unfolded = self.unfold(x).view(b, self.num_groups, ch // self.num_groups, -1, height, width)
        return (kernel * unfolded).sum(3).view(b, ch, height, width)
