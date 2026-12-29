import torch


def mse(true: torch.Tensor, predict: torch.Tensor):
    """
    Compute the mean squared error (MSE) between the true and predicted values.

    Parameters
    ----------
    true : torch.Tensor
        The ground truth values.
    predict : torch.Tensor
        The predicted values.

    Returns
    -------
    torch.Tensor
        The mean squared error, with a gradient. `zae_engine.metrics.mse` returns a float instead.
    """
    true, predict = torch.as_tensor(true), torch.as_tensor(predict)
    if any(t.is_complex() for t in (true, predict)):
        difference = (true - predict).abs()
    elif any(t.is_floating_point() for t in (true, predict)):
        difference = true - predict
    else:
        difference = (true.long() - predict.long()).float()  # unsigned types cannot hold negative differences
    # Squares exceed the range of half precision.
    return (difference.to(torch.promote_types(difference.dtype, torch.float32)) ** 2).mean()
