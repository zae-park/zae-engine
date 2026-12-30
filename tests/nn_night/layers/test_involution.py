from random import randint

import unittest

import pytest
import torch

from zae_engine.nn_night import Inv1d, Inv2d


class TestInv1d(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        pass

    def setUp(self) -> None:
        self.ch = 16
        self.stride = 1
        self.group = 2

    def tearDown(self) -> None:
        pass

    def test_divide(self):
        random_ch = randint(3, 32)  # ch must be more than reduction ratio
        random_dim = randint(6, 2048)  # leaves two values per channel for BatchNorm at the largest stride
        random_stride = randint(1, 5)
        sample = torch.zeros(1, random_ch, random_dim)
        if random_ch % self.group:
            with self.assertRaises(AssertionError):
                inv = Inv1d(random_ch, num_groups=self.group, kernel_size=3, stride=random_stride, reduction_ratio=3)
        else:
            inv = Inv1d(random_ch, num_groups=self.group, kernel_size=3, stride=random_stride, reduction_ratio=3)
            if random_dim % random_stride:
                with self.assertRaises(AssertionError):
                    inv(sample)
            else:
                inv(sample)

    def test_num_groups(self):
        random_ch = randint(1, 32)
        sample = torch.zeros(1, random_ch, 2048)
        mismatch_group = randint(1, 100)
        if random_ch % mismatch_group == 0:
            mismatch_group += 1

        with self.assertRaises(AssertionError):
            inv_layer = Inv1d(random_ch, num_groups=mismatch_group, kernel_size=3, stride=3, reduction_ratio=3)
            inv_layer(sample)


def involution(x, kernels, groups, size, stride):
    """The formula of the paper: weight the neighbors of every output position with the kernel of this position."""
    b, ch, height, width = x.shape
    padded = torch.nn.functional.pad(x, (size[1] // 2,) * 2 + (size[0] // 2,) * 2)
    out = torch.zeros(b, ch, height // stride[0], width // stride[1], dtype=x.dtype)
    kernels = kernels.reshape(b, groups, *size, *out.shape[2:])
    for c in range(ch):
        for i in range(out.shape[2]):
            for j in range(out.shape[3]):
                top, left = i * stride[0], j * stride[1]
                patch = padded[:, c, top : top + size[0], left : left + size[1]]
                out[:, c, i, j] = (patch * kernels[:, c * groups // ch, :, :, i, j]).sum((1, 2))
    return out


def normalize(x, eps=1e-5):
    axes = [0, *range(2, x.ndim)]
    x = x - x.mean(axes, keepdim=True)
    return x / (x.square().mean(axes, keepdim=True) + eps).sqrt()


@pytest.mark.parametrize("stride", (1, 2, 3))
@pytest.mark.parametrize("paper", (False, True))
def test_1d_equals_formula(stride, paper):
    torch.manual_seed(0)
    layer = Inv1d(8, 2, 5, stride, 4, **({"pool": "avg", "norm_first": True} if paper else {})).double()
    x = torch.randn(3, 8, 12, dtype=torch.float64)
    parts = x.unflatten(2, (-1, stride))
    hidden = layer.k_gen[0](parts.mean(-1) if paper else parts.amax(-1))
    hidden = normalize(hidden).relu() if paper else normalize(hidden.relu())
    expected = involution(x[:, :, None], layer.k_gen[3](hidden), 2, (1, 5), (1, stride))[:, :, 0]
    torch.testing.assert_close(layer(x), expected)


@pytest.mark.parametrize("groups, size, stride", ((1, 3, 1), (2, 5, 2), (8, 3, 3)))
def test_2d_equals_formula(groups, size, stride):
    torch.manual_seed(0)
    layer = Inv2d(8, groups, size, stride).double()
    x = torch.randn(2, 8, 6, 12, dtype=torch.float64, requires_grad=True)
    pooled = x.unfold(2, stride, stride).unfold(3, stride, stride).mean((-1, -2))
    kernels = layer.k_gen[3](normalize(layer.k_gen[0](pooled)).relu())
    out = layer(x)
    torch.testing.assert_close(out, involution(x, kernels, groups, (size, size), (stride, stride)))
    out.square().sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in (x, *layer.parameters()))


def test_wrong_values_are_described():
    with pytest.raises(ValueError, match="pool"):
        Inv1d(8, 2, 3, 1, 4, pool="mean")
    for options, text in (
        ({"num_groups": 3}, "divide"),
        ({"kernel_size": 4}, "odd"),
        ({"reduction_ratio": 9}, "exceed"),
    ):
        with pytest.raises(ValueError, match=text):
            Inv2d(8, **{"num_groups": 2, **options})
    with pytest.raises(ValueError, match="channels"):
        Inv2d(8, 2)(torch.randn(2, 4, 6, 6))
    with pytest.raises(ValueError, match="stride"):
        Inv2d(8, 2, stride=2)(torch.randn(2, 8, 6, 5))


if __name__ == "__main__":
    unittest.main()
