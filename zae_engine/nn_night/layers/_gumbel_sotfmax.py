import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class GumbelSoftMax(torch.autograd.Function):
    """
    Softmax with a straight-through gradient.

    Despite its name, it adds no Gumbel noise and has no temperature. For the method of [1]_, use
    ``torch.nn.functional.gumbel_softmax``.

    The output is the softmax over the last axis. The backward pass returns the incoming gradient unchanged.

    Methods
    -------
    forward(ctx, *args)
        Returns the softmax of the input.

    backward(ctx, *grad_outputs)
        Computes the backward pass, returning the gradient of the input.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.nn_night import GumbelSoftMax
    >>> x = torch.tensor([0.0, 0.0], requires_grad=True)
    >>> output = GumbelSoftMax.apply(x)
    >>> output.detach()
    tensor([0.5000, 0.5000])
    >>> output.backward(torch.tensor([1.0, 2.0]))
    >>> x.grad
    tensor([1., 2.])

    References
    ----------
    .. [1] https://blog.evjang.com/2016/11/tutorial-categorical-variational.html
    """

    @staticmethod
    def forward(ctx, x):
        """
        Compute the forward pass for the Gumbel-Softmax trick.

        Parameters
        ----------
        ctx : torch.autograd.function
            Context object for storing information to be used in the backward pass.
        *args : tuple
            Expect the first argument to be a single tensor `x`.

        Returns
        -------
        torch.Tensor
            The rounded tensor while retaining differentiability.
        """

        activated = F.softmax(x, dim=-1)
        stopped = x.detach()
        ctx.save_for_backward(x, activated, stopped)
        return x + activated - stopped  # returned rounded tensor.

    @staticmethod
    def backward(ctx, *grad_outputs):
        """
        Compute the backward pass for the Gumbel-Softmax trick.

        Parameters
        ----------
        ctx : torch.autograd.function
            Context object containing saved tensors from the forward pass.
        *grad_outputs : tuple
            Gradients passed from the next layer.

        Returns
        -------
        torch.Tensor
            The gradient of the input tensor.
        """
        grad = grad_outputs[0]
        x, activated, stopped = ctx.saved_tensors
        grad = torch.autograd.grad(x, x, grad)
        return grad
