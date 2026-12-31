import warnings
from typing import Union, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class MorphologicalLayer(nn.Module):
    """
    Morphological operation layer for 1D tensors.

    This layer applies a series of morphological operations such as dilation
    and erosion on the input tensor. Closing fills gaps that are shorter than the window, and opening removes runs that
    are shorter than it. The signal continues with zeros at both ends.

    .. versionchanged:: 1.0.0
       Closing does not shorten runs at the ends of the signal, and even windows do not move the result.

    Parameters
    ----------
    ops : str
        A string where each character represents an operation: 'c' for closing
        (dilation followed by erosion) and 'o' for opening (erosion followed by dilation).
        Other characters are ignored with a warning.
    window_size : List[int]
        A list of window sizes for each operation in `ops`.

    Attributes
    ----------
    post : nn.Sequential
        The sequence of morphological operations.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.operation import MorphologicalLayer
    >>> labels = torch.tensor([[[0.0, 0, 1, 1, 0, 1, 1, 0, 0, 0]]])
    >>> MorphologicalLayer("c", [3])(labels)  # closing fills the gap
    tensor([[[0., 0., 1., 1., 1., 1., 1., 0., 0., 0.]]])
    """

    def __init__(self, ops: str, window_size: List[int]):
        super(MorphologicalLayer, self).__init__()
        if len(ops) != len(window_size):
            warnings.warn(f"{len(ops)} operations but {len(window_size)} window sizes. The surplus is ignored.")

        morph_list = []
        for op, ker in zip(ops, window_size):
            if op.lower() == "c":
                pair = "dilation", "erosion"
            elif op.lower() == "o":
                pair = "erosion", "dilation"
            else:
                warnings.warn(f"Unknown operation {op!r} is ignored. Use 'c' for closing or 'o' for opening.")
                continue
            # Each value belongs to ker windows. The first operation reduces every window that contains a value of the
            # signal, and the second one the ker windows of each value. This restores the length.
            morph_list += [_MorphLayer(int(ker), pair[0], int(ker) - 1), _MorphLayer(int(ker), pair[1], 0)]
        self.post = nn.Sequential(*morph_list)
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        Apply the operations to each channel.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point values of shape (batch, channels, length).

        Returns
        -------
        torch.Tensor
            The result, with the shape of x.
        """
        return self.post(x)


class _MorphLayer(nn.Module):
    """The maximum (dilation) or minimum (erosion) of each window of the signal, after adding zeros at both ends."""

    def __init__(self, kernel_size: int, morph_type: str, padding: int):
        super().__init__()
        self.morph_type = morph_type
        self.padding = padding
        # Not used in the calculation. Keeps the weights and parameters of earlier checkpoints and optimizers valid.
        self.conv = nn.Conv1d(1, kernel_size, kernel_size, bias=False)
        self.conv.weight.data = torch.eye(kernel_size).unsqueeze(1)

    def forward(self, x):
        sign = 1 if self.morph_type == "dilation" else -1
        padded = nn.functional.pad(sign * x, (self.padding, self.padding))
        return sign * nn.functional.max_pool1d(padded, self.conv.kernel_size[0], stride=1)


def arg_nearest(
    arr: Union[np.ndarray, torch.Tensor], value: int, return_value: bool = True
) -> Union[int, Tuple[int, int]]:
    """
    Find the index of the nearest value in the array to the given reference value.
    Optionally, also return the nearest value itself.

    Parameters
    ----------
    arr : Union[np.ndarray, torch.Tensor]
        The input sorted array. Must be in ascending order.
    value : int
        The reference value to find the nearest element for.
    return_value : bool, optional
        Whether to return the nearest value along with its index.
        - If `True`, returns a tuple `(index, nearest_value)`.
        - If `False`, returns only the `index` of the nearest value.
        Default is `True`.

    Returns
    -------
    Union[int, Tuple[int, int]]
        - If `return_value` is `True`, returns a tuple containing:
            - `index` (int): The index of the nearest element in the array.
            - `nearest_value` (int): The nearest value to the reference `value`.
        - If `return_value` is `False`, returns only:
            - `index` (int): The index of the nearest element in the array.

    Raises
    ------
    ValueError
        If `arr` is not a one-dimensional sorted array.
    TypeError
        If `arr` is neither a NumPy array nor a PyTorch tensor.

    Examples
    --------
    >>> import numpy as np
    >>> from zae_engine.operation import arg_nearest
    >>> index, value = arg_nearest(np.array([1, 3, 5, 7, 9]), 6)  # the array must be sorted
    >>> print(index, value)
    2 5
    >>> print(arg_nearest(np.array([1, 3, 5, 7, 9]), 6, return_value=False))
    2
    """
    # Check if the input array is a PyTorch tensor and convert it to a NumPy array
    if isinstance(arr, torch.Tensor):
        arr = arr.numpy()
    elif not isinstance(arr, np.ndarray):
        raise TypeError("Input array must be a NumPy array or a PyTorch tensor.")

    # Ensure the array is one-dimensional
    if arr.ndim != 1:
        raise ValueError("Input array must be one-dimensional.")

    # Check if the array is sorted in ascending order
    if not np.all(arr[:-1] <= arr[1:]):
        raise ValueError("Input array must be sorted in ascending order.")

    # Use np.searchsorted to find the insertion index for the reference value
    i_gap = np.searchsorted(arr, value)

    # Handle boundary conditions
    if i_gap == 0:
        nearest_index = 0
        nearest_value = arr[0]  # Value is smaller than the smallest element in the array
    elif i_gap == len(arr):
        nearest_index = len(arr) - 1
        nearest_value = arr[-1]  # Value is larger than the largest element in the array
    else:
        left, right = arr[i_gap - 1], arr[i_gap]
        # Determine which of the two neighboring values is closer to the reference value
        if abs(value - left) <= abs(right - value):
            nearest_index = i_gap - 1
            nearest_value = left
        else:
            nearest_index = i_gap
            nearest_value = right

    # Return the result based on the return_value flag
    if return_value:
        return nearest_index, int(nearest_value)
    else:
        return nearest_index
