"""Metrics and losses with labels, small integer types, half precision and keyword arguments."""

import numpy as np
import pytest
import torch

from zae_engine import loss
from zae_engine.metrics import (
    BijectiveMetrix,
    accuracy,
    confusion_matrix,
    f_beta,
    giou,
    miou,
    mse,
    peak_signal_to_noise,
    rms,
)
from zae_engine.metrics.signals import qilv


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16"])
def test_small_integers_do_not_overflow(dtype):
    a, b = np.array([1, 200], dtype=dtype), np.array([3, 100], dtype=dtype)
    expected = (4 + 100**2) / 2
    for first, second in ((a, b), (torch.tensor(a), torch.tensor(b))):
        assert loss.mse(first, second).item() == mse(first, second) == expected
        assert rms(first) == pytest.approx(((1 + 200**2) / 2) ** 0.5)
        assert giou(first[None], second[None]).item() == pytest.approx(97 / 199)
    intervals = np.array([[0, 2]], dtype=dtype), np.array([[4, 6]], dtype=dtype)
    assert giou(*intervals).item() == pytest.approx(-1 / 3)


def test_mse_keeps_the_gradient():
    predict = torch.tensor([1.0, 2.0], requires_grad=True)
    loss.mse(torch.tensor([0, 0], dtype=torch.uint8), predict).backward()
    assert predict.grad.tolist() == [1, 2]


def test_peak_signal_to_noise():
    signal = np.arange(1.0, 6)
    assert peak_signal_to_noise(signal, signal + 0.5) == pytest.approx(20, abs=1e-4)


def test_keyword_arguments_are_converted():
    a, b = np.array([0, 1, 1]), np.array([0, 1, 0])
    assert miou(img1=a, img2=b).item() == miou(a, b).item() == loss.mIoU(a, b).item() == 0.5
    assert confusion_matrix(y_hat=a, y_true=b, num_classes=2).tolist() == [[1, 1], [0, 1]]
    signal, window = torch.rand(20), torch.ones(3)
    assert qilv(signal1=signal, signal2=signal, window=window) == qilv(signal, signal, window)


def test_confusion_matrix():
    true, hat = torch.randint(0, 4, (3, 50)), torch.randint(0, 4, (3, 50))
    expected = torch.zeros(4, 4)
    for t, h in zip(true.flatten(), hat.flatten()):
        expected[t, h] += 1
    result = confusion_matrix(hat, true, 4)
    assert result.dtype == torch.float32 and torch.equal(result, expected)
    assert f_beta(hat.numpy(), true.numpy(), 1.0, 4) == pytest.approx((hat == true).float().mean().item(), abs=1e-4)
    with pytest.raises(IndexError, match="label 4, but num_classes is 4"):
        confusion_matrix(torch.tensor([0, 1]), torch.tensor([0, 4]), 4)
    with pytest.raises(IndexError, match="whole numbers"):
        confusion_matrix(torch.tensor([0.7, 1.6]), torch.tensor([0, 1]), 2)
    with pytest.warns(UserWarning, match="1 positions with a negative label"):
        assert confusion_matrix(torch.tensor([0, 1]), torch.tensor([0, -1]), 2).tolist() == [[1, 0], [0, 0]]


def test_accuracy_is_one_number():
    result = accuracy(torch.tensor([[0, 1, 2], [0, 1, 2]]), torch.tensor([[0, 1, 0], [0, 0, 0]]))
    assert result.shape == () and result.item() == 0.5


def test_soft_miou_in_half_precision():
    true = torch.zeros(1, 300, 300, dtype=torch.long)
    prob = torch.full((1, 2, 300, 300), 0.5)
    assert torch.allclose(loss.soft_miou(prob.half(), true), loss.soft_miou(prob, true))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_arcface_in_reduced_precision(dtype):
    module = loss.ArcFaceLoss(4, 2)
    with torch.no_grad():
        module.weight.copy_(torch.eye(2, 4))
    features, labels = torch.eye(2, 4), torch.tensor([0, 1])
    expected = module(features, labels)
    own = features.to(dtype).requires_grad_()
    with torch.autocast("cpu", dtype):
        results = [module(own, labels), module(features, labels)]
    for result in results:
        assert result.dtype == torch.float32 and torch.allclose(result, expected)
    torch.nn.functional.cross_entropy(results[0], labels).backward()
    assert module.weight.grad.isfinite().all() and own.grad.isfinite().all()


def runs(*parts):
    return np.concatenate([np.full(length, value) for value, length in parts])


def test_neighboring_runs_of_other_classes_stay_separate():
    result = BijectiveMetrix(runs((1, 50), (3, 50)), runs((1, 50), (2, 50)), num_classes=3)
    assert result.bijective_run_pair.tolist() == [[0, 0, 1, 1], [1, 1, 3, 2]]
    assert result.bijective_mat[1, 1] == result.bijective_mat[2, 3] == 1 and result.bijective_count == 2
    assert result.bijective_f1 == pytest.approx(0.5, abs=1e-6) and result.bijective_acc == pytest.approx(0.5, abs=1e-6)


def test_runs_are_paired_by_overlap():
    result = BijectiveMetrix(runs((0, 10), (1, 90)), runs((2, 3), (0, 37), (1, 60)), num_classes=2)
    assert result.bijective_run_pair.tolist() == [[0, 1, 1, 1]]


def test_short_gaps_in_one_class_are_closed():
    label = runs((1, 30), (0, 10))
    for gap in ((0, 5), (2, 1)):  # background, or a run that is too short
        prediction = runs((1, 10), gap, (1, 20 - gap[1]), (0, 10))
        assert [(r.start_index, r.end_index) for r in BijectiveMetrix(prediction, label, 2).pred_runs] == [(0, 29)]
    assert len(BijectiveMetrix(runs((1, 10), (0, 6), (1, 14), (0, 10)), label, 2).pred_runs) == 2


def test_pairs_equal_a_comparison_of_all_runs():
    rng = np.random.default_rng(0)
    for _ in range(50):
        prediction, label = (np.repeat(rng.integers(0, 3, 12), rng.integers(1, 12, 12))[:60] for _ in range(2))
        length = min(len(prediction), len(label))
        result = BijectiveMetrix(prediction[:length], label[:length], 2)
        expected = []
        for i, p in enumerate(result.pred_runs):
            for j, r in enumerate(result.label_runs):
                a, b = set(range(p.start_index, p.end_index + 1)), set(range(r.start_index, r.end_index + 1))
                if len(a & b) / len(a | b) > 0.5:
                    expected.append([i, j, p.value, r.value])
        assert result.bijective_run_pair.tolist() == expected


def test_other_inputs_that_worked_in_0_8_0():
    values = np.arange(4.0)
    assert mse(signal1=values[::-1], signal2=values) == mse(values[::-1], values) == 5
    z = torch.tensor([1 + 2j, 3 - 1j])
    assert rms(z) == pytest.approx((z**2).mean().sqrt().item())
    assert loss.mse(z, z + 1j).item() == 1
    flags = np.array([False, True, True])
    assert BijectiveMetrix(flags, flags, 1).injective_mat.tolist() == [[0, 0], [0, 1]]
    assert loss.mse(torch.full((2,), 1000.0).half(), torch.zeros(2).half()).item() == 1e6
    empty = torch.zeros(2, dtype=torch.long, device="meta")
    assert loss.ArcFaceLoss(4, 2).to("meta")(torch.rand(2, 4, device="meta"), empty).shape == (2, 2)


def test_only_library_functions_convert_keyword_arguments():
    from zae_engine.utils.decorators import np2torch, torch2np

    for decorator, value in ((np2torch(torch.float32), np.ones(2)), (torch2np(np.float32), torch.ones(2))):
        assert decorator(lambda **kwargs: kwargs["value"])(value=value) is value
