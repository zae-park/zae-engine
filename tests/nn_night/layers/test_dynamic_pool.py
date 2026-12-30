import copy
import math

import pytest
import torch

from zae_engine.nn_night import DynOPool, DynOPool1d, DynOPool2d


def interpolate(image, row, column):
    """Bilinear value of a (channels, height, width) tensor at a position in pixels, repeated beyond its border."""
    height, width = image.shape[1:]
    row, column = min(max(row, 0), height - 1), min(max(column, 0), width - 1)
    top, left = min(int(row), max(height - 2, 0)), min(int(column), max(width - 2, 0))
    bottom, right = min(top + 1, height - 1), min(left + 1, width - 1)
    down, across = row - top, column - left
    upper = image[:, top, left] * (1 - across) + image[:, top, right] * across
    lower = image[:, bottom, left] * (1 - across) + image[:, bottom, right] * across
    return upper * (1 - down) + lower * down


def published(x, size, delta):
    """Equations 1 and 2 of the paper in a loop. `delta` is the distance from the cell centers."""
    out = torch.empty(*x.shape[:2], *size, dtype=x.dtype)
    pixel = lambda q, length: (q + 1) / 2 * length - 0.5
    for n, image in enumerate(x):
        for i in range(size[0]):
            for j in range(size[1]):
                center = (2 * i + 1) / size[0] - 1, (2 * j + 1) / size[1] - 1
                queries = [(center[0] + a * delta[0], center[1] + b * delta[1]) for a in (-1, 1) for b in (-1, 1)]
                points = [interpolate(image, pixel(r, x.shape[2]), pixel(c, x.shape[3])) for r, c in queries]
                out[n, :, i, j] = torch.stack(points).amax(0)
    return out


@pytest.mark.parametrize("ratio", [(0.5, 0.5), (0.43, 0.71), (1.3, 0.6), (0.01, 1.0)])
def test_equals_paper(ratio):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 9, 14, dtype=torch.float64)
    layer = DynOPool2d(ratio).double()
    size = [round(max(n * r, 1.5)) for n, r in zip(x.shape[2:], ratio)]
    out = layer(x)
    torch.testing.assert_close(out, published(x, size, [0.5 / n for n in size]), atol=1e-12, rtol=0)
    signal = DynOPool1d(ratio[1]).double()(x[:, :, 0])
    torch.testing.assert_close(
        signal, published(x[:, :, :1], (1, size[1]), (0, 0.5 / size[1]))[:, :, 0], atol=1e-12, rtol=0
    )


def test_half_of_an_even_size_is_max_pooling():
    x = torch.randn(2, 3, 8, 12)
    torch.testing.assert_close(DynOPool2d()(x), torch.nn.functional.max_pool2d(x, 2))
    torch.testing.assert_close(DynOPool1d()(x[0]), torch.nn.functional.max_pool1d(x[0], 2))


def test_gradient_of_alpha_equals_paper():
    """The output size counts as continuous and moves the query points, while the cell centers stay (figure 3)."""
    torch.manual_seed(1)
    x = torch.randn(2, 3, 9, 14, dtype=torch.float64)
    layer = DynOPool2d((0.43, 0.71)).double()
    layer(x).sin().sum().backward()
    size, step = [4, 10], 1e-6
    for axis in range(2):
        change = []
        for sign in (1, -1):
            delta = [0.5 / n for n in size]
            delta[axis] += sign * step
            change.append(published(x, size, delta).sin().sum())
        by_delta = (change[0] - change[1]) / (2 * step)
        by_size = by_delta * -0.5 / size[axis] ** 2
        expected = by_size * -x.shape[2 + axis] / layer.alpha[axis].item() ** 2
        assert layer.alpha.grad[axis].item() == pytest.approx(expected.item(), rel=1e-4) and expected.abs() > 1e-3


@pytest.mark.parametrize("length", [24, 56, 224])
def test_gradient_does_not_depend_on_rounding(length):
    """With a ratio of 0.5, all points lie on pixels, where the slope changes."""
    torch.manual_seed(0)
    x = torch.randn(2, 4, length, length, dtype=torch.float64)
    gradients = []
    for dtype in (torch.float32, torch.float64):
        layer = DynOPool2d().to(dtype)
        layer(x.to(dtype)).sin().sum().backward()
        gradients.append(layer.alpha.grad.double())
    torch.testing.assert_close(*gradients, rtol=1e-4, atol=1e-3)


def test_complexity_equals_paper():
    """Operations per position times positions give equation 7."""
    layer, conv_macs = DynOPool2d(), 3 * 3 * 16 * 32
    layer(torch.randn(1, 16, 32, 32))
    initial = conv_macs * layer.positions().item()
    with torch.no_grad():
        layer.alpha.copy_(torch.tensor([4.0, 1.0]))
    layer(torch.randn(1, 16, 32, 32))
    loss = conv_macs * layer.positions()
    assert loss.item() == pytest.approx((8 * 32) / (16 * 16) * initial)
    loss.backward()
    assert (layer.alpha.grad < 0).all()  # a step against the gradient makes the output smaller


def test_size_is_learned():
    torch.manual_seed(0)
    layer = DynOPool2d()
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), layer, torch.nn.Conv2d(4, 4, 3))
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
    sizes = []
    for _ in range(40):
        out = model(torch.randn(2, 1, 32, 32))
        sizes.append(out.shape[-1])
        optimizer.zero_grad()
        (0.02 * layer.positions()).backward()
        optimizer.step()
    assert sizes[0] == 14 and sizes == sorted(sizes, reverse=True) and sizes[-1] <= 10
    copy.deepcopy(model)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision(dtype):
    x = torch.randn(1, 2, 3000)
    out = DynOPool1d(0.71).to(dtype)(x.to(dtype))
    ratio = 1 / torch.tensor(1 / 0.71).to(dtype).item()
    assert out.dtype == dtype and out.shape[-1] == round(3000 * ratio)
    with torch.autocast("cpu", torch.bfloat16):
        torch.testing.assert_close(DynOPool1d(0.71)(x), DynOPool1d(0.71)(x))


def test_former_files_load():
    model = torch.nn.Sequential(torch.nn.Conv1d(2, 2, 1), DynOPool1d(0.7))
    state = model.state_dict()
    del state["1.alpha"]
    state["1.ratio"] = torch.ones(1)
    with pytest.warns(UserWarning, match="Train this model again"):
        model.load_state_dict(state)
    assert model[1].ratio.item() == pytest.approx(0.7) and "1.ratio" in state


def test_wrong_values_are_described():
    for ratio in (0, -1.0, (0.5,), (0.5, 0.0)):
        with pytest.raises(ValueError, match="ratio"):
            DynOPool2d(ratio)
    with pytest.raises(ValueError, match="4 axes"):
        DynOPool2d()(torch.randn(2, 3, 8))
    layer = DynOPool1d()
    with pytest.raises(RuntimeError, match="Call"):
        layer.positions()
    for value in (-0.1, 0.0, math.nan):
        torch.nn.init.constant_(layer.alpha, value)
        with pytest.raises(ValueError, match="lower learning rate"):
            layer(torch.randn(2, 3, 8))


def test_former_name_warns_and_works():
    with pytest.warns(FutureWarning, match="removed in zae-engine 1.0.0. Use DynOPool1d") as caught:
        former = DynOPool(0.7)
    assert caught[0].filename == __file__ and isinstance(former, DynOPool1d)
    layer = DynOPool1d()
    layer.load_state_dict(former.state_dict())
    x = torch.randn(2, 3, 20)
    assert layer(x).equal(former(x)) and layer(x).shape[-1] == 14
