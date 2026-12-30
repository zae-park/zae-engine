from contextlib import nullcontext

import torch
import torch.nn.functional as F


def _full_precision(tensor: torch.Tensor):
    """Turn autocast off, because the exponents exceed the range of half precision."""
    device = tensor.device.type
    return torch.autocast(device, enabled=False) if torch.amp.is_autocast_available(device) else nullcontext()


def nt_xent(first: torch.Tensor, second: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """
    Compute the contrastive loss of SimCLR (NT-Xent) for two views of the same samples.

    Each vector has to find the other view of its sample among all other vectors of the batch. With several processes,
    only the vectors of the own process are compared.

    Parameters
    ----------
    first : torch.Tensor
        Vectors of the first views, of shape (batch_size, dim). Their length does not matter.
    second : torch.Tensor
        Vectors of the second views, in the same order.
    temperature : float, optional
        Smaller values weight similar vectors of other samples more. Default is 0.5.

    Returns
    -------
    torch.Tensor
        The mean loss, in float32 at least.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import nt_xent
    >>> first = torch.eye(4)  # the encoder's output for one view of 4 samples
    >>> nt_xent(first, first) < nt_xent(first, first.roll(1, 0))  # matching views have the smaller loss
    tensor(True)

    References
    ----------
    .. [1] Chen, Ting, et al. "A Simple Framework for Contrastive Learning of Visual Representations." ICML 2020.
           https://arxiv.org/abs/2002.05709
    """
    if first.dim() != 2 or first.shape != second.shape or len(first) < 2:
        raise ValueError(
            "Both views need the same shape (batch_size, dim) with at least 2 samples, "
            f"but received {tuple(first.shape)} and {tuple(second.shape)}."
        )
    with _full_precision(first):
        vectors = torch.cat((first, second))
        vectors = F.normalize(vectors.to(torch.promote_types(vectors.dtype, torch.float32)))
        itself = torch.eye(len(vectors), dtype=torch.bool, device=vectors.device)
        similarity = (vectors @ vectors.T / temperature).masked_fill(itself, float("-inf"))
        other_view = torch.arange(len(vectors), device=vectors.device).roll(len(first))
        return F.cross_entropy(similarity, other_view)


def distillation(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 4.0) -> torch.Tensor:
    """
    Compute the loss of knowledge distillation, which brings the logits of a student close to those of a teacher.

    Add it to the loss for the labels. It is the KL divergence of the softened probabilities, times `temperature` ** 2,
    so that the size of the gradient depends little on the temperature.

    Parameters
    ----------
    student : torch.Tensor
        Logits of shape (batch_size, classes, ...).
    teacher : torch.Tensor
        Logits of the same shape. They get no gradient.
    temperature : float, optional
        Larger values give more weight to the unlikely classes. Default is 4.0.

    Returns
    -------
    torch.Tensor
        The mean over the samples and further axes, in float32 at least.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import distillation
    >>> teacher = torch.tensor([[4.0, 1.0, 0.0]])
    >>> round(distillation(teacher.clone(), teacher).item(), 4)
    0.0
    >>> round(distillation(torch.zeros(1, 3), teacher).item(), 4)
    1.5406

    References
    ----------
    .. [1] Hinton, Geoffrey, et al. "Distilling the Knowledge in a Neural Network." 2015.
           https://arxiv.org/abs/1503.02531
    """
    if student.shape != teacher.shape or student.dim() < 2:
        raise ValueError(
            "Student and teacher need logits of the same shape (batch_size, classes, ...), "
            f"but received {tuple(student.shape)} and {tuple(teacher.shape)}."
        )
    with _full_precision(student):
        dtype = torch.promote_types(student.dtype, torch.float32)
        student, teacher = (F.log_softmax(v.to(dtype) / temperature, dim=1) for v in (student, teacher.detach()))
        return F.kl_div(student, teacher, reduction="none", log_target=True).sum(dim=1).mean() * temperature**2
