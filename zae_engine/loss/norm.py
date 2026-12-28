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
    if not torch.is_floating_point(true) and not torch.is_floating_point(predict):
        true, predict = true.long(), predict.long()  # unsigned types cannot hold negative differences
    difference = true - predict
    if not torch.is_floating_point(difference):
        difference = difference.float()
    return (difference**2).mean()
