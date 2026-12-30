from typing import Union, Optional

import torch
import torch.nn.functional as F


def cross_entropy(logit: torch.Tensor, y_hot: torch.Tensor, class_weights: Union[torch.Tensor, None] = None):
    """
    Compute the binary cross-entropy loss with logits.

    Parameters
    ----------
    logit : torch.Tensor
        The predicted logits.
    y_hot : torch.Tensor
        The one-hot encoded true labels.
    class_weights : Union[torch.Tensor, None], optional
        A manual rescaling weight given to each class. If given, it has to be a Tensor of size `C`.

    Returns
    -------
    torch.Tensor
        The computed binary cross-entropy loss.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import cross_entropy
    >>> round(cross_entropy(torch.tensor([[2.0, -2.0]]), torch.tensor([[1, 0]])).item(), 4)
    0.1269
    """
    loss = F.binary_cross_entropy_with_logits(logit, y_hot.float(), weight=class_weights)
    return loss


def compute_gram_matrix(batch: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """
    Compute the dot-product for all combinations of vectors in a batch (Gram matrix), after scaling them to length 1.

    Parameters
    ----------
    batch : torch.Tensor
        The input batch tensor with shape [Batch, N] where N is the length of each vector.
    reduce : bool, optional
        If True (default), returns the average of the dot-product values.
        If False, returns a matrix with dot-product values for each vector combination in the batch (Gram matrix).

    Returns
    -------
    torch.Tensor
        If reduce is True, returns a scalar tensor, the average of the dot-product values.
        If reduce is False, returns a tensor of shape [Batch, Batch] where each value represents
        the dot-product between two vectors (Gram matrix).
    """
    norm = torch.norm(batch, dim=1, keepdim=True)
    normalized = batch / norm  # [batch, N]

    # Compute the Gram matrix
    gram_matrix = torch.mm(normalized, normalized.t())  # [batch, batch]

    if reduce:
        return gram_matrix.mean()
    else:
        return gram_matrix
