import torch

from zae_engine.loss.norm import mse


def test_mse_averages_squared_errors():
    actual = torch.tensor([1.0, 3.0])
    predicted = torch.tensor([3.0, 3.0])
    assert float(mse(actual, predicted)) == 2.0
