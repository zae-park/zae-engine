"""Forward and backward passes of layers on a GPU, compared with the CPU."""

import copy

import pytest
import torch

from zae_engine.nn_night import DynOPool1d, DynOPool2d, Inv1d, Inv2d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")

LAYERS = {
    "DynOPool1d": (lambda: DynOPool1d(), 1),
    "DynOPool1d smaller": (lambda: DynOPool1d(0.43), 1),
    "DynOPool2d": (lambda: DynOPool2d(), 2),
    "DynOPool2d larger": (lambda: DynOPool2d((1.3, 0.71)), 2),
    "Inv1d": (lambda: Inv1d(8, 2, 5, 2, 4), 1),
    "Inv1d paper": (lambda: Inv1d(8, 2, 5, 2, 4, pool="avg", norm_first=True), 1),
    "Inv2d": (lambda: Inv2d(8, 2, 5, 2), 2),
}


def build(name):
    """A model with weights before and after the layer, so that gradients have to pass it."""
    layer, dims = LAYERS[name]
    conv, pool = (torch.nn.Conv1d, "AdaptiveAvgPool1d") if dims == 1 else (torch.nn.Conv2d, "AdaptiveAvgPool2d")
    torch.manual_seed(0)
    head = getattr(torch.nn, pool)(1), torch.nn.Flatten(), torch.nn.Linear(8, 3)
    model = torch.nn.Sequential(conv(2, 8, 3, padding=1), layer(), conv(8, 8, 3, padding=1), torch.nn.GELU(), *head)
    return model, torch.randn(8, 2, *(24,) * dims), torch.arange(8) % 3


def loss_of(model, x, y):
    loss = torch.nn.functional.cross_entropy(model(x), y)
    if hasattr(model[1], "positions"):
        loss = loss + 1e-3 * model[1].positions()
    return loss


def gradients(model, x, y, device):
    model, x = copy.deepcopy(model).to(device), x.detach().to(device).requires_grad_()
    loss = loss_of(model, x, y.to(device))
    loss.backward()
    found = {name: p.grad for name, p in model.named_parameters()}
    assert all(g is not None and g.abs().sum() > 0 for g in found.values())
    return {name: g.cpu() for name, g in {**found, "input": x.grad, "loss": loss.detach()}.items()}


@pytest.mark.parametrize("dtype, limit", [(torch.float64, 1e-9), (torch.float32, 1e-3)])
@pytest.mark.parametrize("name", LAYERS)
def test_gradients_equal_cpu_on_cuda(name, dtype, limit):
    model, x, y = build(name)
    model, x = model.to(dtype), x.to(dtype)
    expected = gradients(model, x, y, "cpu")
    for key, value in gradients(model, x, y, "cuda").items():
        torch.testing.assert_close(value, expected[key], rtol=limit, atol=limit / 10, msg=lambda m: f"{key}: {m}")


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("name", LAYERS)
def test_training_on_cuda(name, precision):
    model, x, y = build(name)
    model, x, y = model.cuda(), x.cuda(), y.cuda()
    before = {key: p.detach().clone() for key, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=1024.0)
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        with torch.autocast("cuda", torch.float16, enabled=precision == "fp16"):
            loss = loss_of(model, x, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    for key, p in model.named_parameters():
        assert p.isfinite().all() and not p.equal(before[key]), key


@pytest.mark.parametrize("name", [name for name in LAYERS if name.startswith("DynOPool")])
def test_gradients_repeat_on_cuda(name):
    model, x, y = build(name)
    first, second = (gradients(model, x, y, "cuda")["1.alpha"] for _ in range(2))
    torch.testing.assert_close(first, second, rtol=1e-6, atol=0)
