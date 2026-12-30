import math

import pytest
import torch
import torch.nn.functional as F

from zae_engine.loss import distillation, nt_xent

devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


def test_nt_xent_follows_the_formula():
    torch.manual_seed(0)
    first, second = torch.randn(4, 6), torch.randn(4, 6)
    z = torch.cat((first, second))
    total = 0.0
    for i in range(8):
        similarity = [math.exp(float(F.cosine_similarity(z[i], z[k], dim=0)) / 0.3) for k in range(8)]
        total -= math.log(similarity[(i + 4) % 8] / sum(s for k, s in enumerate(similarity) if k != i))
    assert float(nt_xent(first, second, 0.3)) == pytest.approx(total / 8, rel=1e-5)
    # Neither the length nor the order of the views matters.
    torch.testing.assert_close(nt_xent(first * 7, second, 0.3), nt_xent(second, first, 0.3))


def test_nt_xent_prefers_equal_views():
    vectors = torch.eye(6)
    assert nt_xent(vectors, vectors, 0.1) < 0.01 < nt_xent(vectors, vectors.roll(1, 0), 0.1)


def test_distillation_follows_the_formula():
    torch.manual_seed(0)
    student, teacher = torch.randn(3, 5, requires_grad=True), torch.randn(3, 5, requires_grad=True)
    p, q = (teacher / 2).softmax(1), (student / 2).softmax(1)
    loss = distillation(student, teacher, 2.0)
    torch.testing.assert_close(loss, (p * (p / q).log()).sum(1).mean() * 4)
    loss.backward()
    assert teacher.grad is None and student.grad.abs().sum() > 0
    assert float(distillation(teacher + 3, teacher)) == pytest.approx(0, abs=1e-6)


def test_distillation_averages_further_axes():
    student, teacher = torch.randn(2, 4, 3, 5), torch.randn(2, 4, 3, 5)
    flat = [v.movedim(1, -1).reshape(-1, 4) for v in (student, teacher)]
    torch.testing.assert_close(distillation(student, teacher), distillation(*flat))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("autocast", [False, True])
def test_precision(device, dtype, autocast):
    first = (torch.randn(8, 16, device=device, dtype=torch.float32) * 50).to(dtype).requires_grad_()
    second = (torch.randn(8, 16, device=device, dtype=torch.float32) * 50).to(dtype)
    # float16 instead of the default of the GPU: a T4 has no native bfloat16.
    with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16, enabled=autocast):
        losses = nt_xent(first, second, 0.01), distillation(first, second, 1.0)
    for loss in losses:
        assert loss.dtype == torch.promote_types(dtype, torch.float32) and loss.isfinite()
        assert torch.autograd.grad(loss, first)[0].isfinite().all()


def test_wrong_shapes():
    with pytest.raises(ValueError, match="same shape"):
        nt_xent(torch.randn(4, 3), torch.randn(5, 3))
    with pytest.raises(ValueError, match="at least 2"):
        nt_xent(torch.randn(1, 3), torch.randn(1, 3))
    with pytest.raises(ValueError, match="same shape"):
        distillation(torch.randn(4, 3), torch.randn(4, 2))
