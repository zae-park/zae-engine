import warnings
from typing import Dict, Any
import numpy as np
import torch
from torch.nn import functional as F
from scipy import signal
from sklearn.preprocessing import MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class UnifiedChunker:
    """
    Unified Chunker Class: Splits input data into chunks based on the tensor's dimensionality.

    Parameters
    ----------
    chunk_size : int
        The size of each chunk.
    overlap : int, optional
        The overlap size between consecutive chunks. Default is 0.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import UnifiedChunker
    >>> chunker = UnifiedChunker(chunk_size=4, overlap=2)
    >>> batch = chunker({"x": torch.arange(8.0), "y": torch.tensor([1])})
    >>> batch["x"]
    tensor([[0., 1., 2., 3.],
            [2., 3., 4., 5.],
            [4., 5., 6., 7.]])
    >>> batch["y"]
    tensor([1, 1, 1])
    """

    def __init__(self, chunk_size: int, overlap: int = 0):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Splits the batch into chunks.

        Parameters
        ----------
        batch : Dict[str, Any]
            - 'x': torch.Tensor of shape (sequence_length,) or (batch_size, sequence_length)
            - 'y': Optional[torch.Tensor]. Labels of the shape of x are split like x. Other labels are repeated for each
              chunk of their sample. For a batch, their shape is (batch_size, ...). For a single signal, they may have
              a batch axis of size 1.
            - 'fn': Optional[Any]. Repeated for each chunk. A list has one item per sample.

        Returns
        -------
        Dict[str, Any]
            The batch after splitting into chunks.
        """
        if "x" not in batch:
            raise KeyError("Batch must contain 'x' key.")

        x = batch["x"]
        y = batch.get("y", None)
        fn = batch.get("fn", None)

        if not isinstance(x, torch.Tensor):
            raise TypeError("'x' must be a torch.Tensor.")

        if x.dim() == 1:
            # Handle 1D tensor
            chunks = self._split_1d(x)
        elif x.dim() == 2:
            # Handle 2D tensor (split each sample in the batch)
            chunks = self._split_2d(x)
        else:
            raise ValueError("Unsupported tensor dimension. Only 1D and 2D tensors are supported.")

        # Process 'y' if it exists (e.g., repeat or average based on chunking)
        if y is not None:
            y_chunks = self._process_y(y, x.shape)
            batch["y"] = y_chunks

        # Process 'fn' if it exists (e.g., repeat to match chunks)
        if fn is not None:
            fn_chunks = self._process_fn(fn, x.shape)
            batch["fn"] = fn_chunks

        # Update 'x' in the batch with the chunks
        batch["x"] = chunks

        return batch

    def _split_1d(self, x: torch.Tensor) -> torch.Tensor:
        """
        Splits a 1D tensor into chunks.

        Parameters
        ----------
        x : torch.Tensor
            Shape: (sequence_length,)

        Returns
        -------
        torch.Tensor
            The tensor split into chunks. Shape: (num_chunks, chunk_size)
        """
        x_np = x.cpu().numpy()
        chunks = self._create_chunks(x_np, self.chunk_size, self.overlap)
        chunks_tensor = torch.tensor(chunks, dtype=x.dtype, device=x.device)
        return chunks_tensor

    def _split_2d(self, x: torch.Tensor) -> torch.Tensor:
        """
        Splits a 2D tensor into chunks for each sample in the batch.

        Parameters
        ----------
        x : torch.Tensor
            Shape: (batch_size, sequence_length)

        Returns
        -------
        torch.Tensor
            The tensor split into chunks. Shape: (batch_size * num_chunks, chunk_size)
        """
        batch_size, seq_length = x.shape
        x_np = x.cpu().numpy()
        chunks = []
        for i in range(batch_size):
            sample_chunks = self._create_chunks(x_np[i], self.chunk_size, self.overlap)
            chunks.append(sample_chunks)
        chunks_np = np.vstack(chunks)
        chunks_tensor = torch.tensor(chunks_np, dtype=x.dtype, device=x.device)
        return chunks_tensor

    def _create_chunks(self, data: np.ndarray, chunk_size: int, overlap: int) -> np.ndarray:
        """
        Splits data into chunks.

        Parameters
        ----------
        data : np.ndarray
            1D data array.
        chunk_size : int
            Size of each chunk.
        overlap : int
            Overlap size between chunks.

        Returns
        -------
        np.ndarray
            Array of chunks. Shape: (num_chunks, chunk_size)
        """
        step = chunk_size - overlap
        chunks = []
        for i in range(self._get_num_chunks(len(data))):
            start = i * step
            end = start + chunk_size
            chunk = data[start:end]
            if len(chunk) < chunk_size:
                # Pad with the last value if chunk is incomplete
                pad_width = chunk_size - len(chunk)
                chunk = np.pad(chunk, (0, pad_width), mode="edge")
            chunks.append(chunk)
        return np.array(chunks, dtype=data.dtype).reshape(-1, chunk_size)

    def _process_y(self, y: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """
        Processes 'y' values to match the chunked 'x'.

        Parameters
        ----------
        y : torch.Tensor
            Original 'y' values. Shape: (batch_size, ...) or the shape of 'x', and any shape for a single signal.
        x_shape : torch.Size
            Shape of 'x' before the split.

        Returns
        -------
        torch.Tensor
            Processed 'y' values, with one row for each chunk.
        """
        if y.shape == x_shape:
            return self._split_1d(y) if len(x_shape) == 1 else self._split_2d(y)
        if len(x_shape) == 1 and (y.dim() == 0 or y.shape[0] != 1):
            y = y.unsqueeze(0)  # the label of the only sample
        return y.repeat_interleave(self._get_num_chunks(x_shape[-1]), dim=0)

    def _process_fn(self, fn: Any, x_shape: torch.Size) -> list:
        """
        Processes 'fn' values to match the chunked 'x'.

        Parameters
        ----------
        fn : Any
            Original 'fn' value, or a list with one value per sample.
        x_shape : torch.Size
            Shape of 'x' before the split.

        Returns
        -------
        list
            One value for each chunk.
        """
        n_samples = 1 if len(x_shape) == 1 else x_shape[0]
        values = fn if isinstance(fn, list) and len(fn) == n_samples else [fn] * n_samples
        return [value for value in values for _ in range(self._get_num_chunks(x_shape[-1]))]

    def _get_num_chunks(self, length: int) -> int:
        """
        Calculates the number of chunks for a given data length.

        Parameters
        ----------
        length : int
            Length of the original data.

        Returns
        -------
        int
            Number of chunks.
        """
        step = self.chunk_size - self.overlap
        if length == 0:
            return 0
        # Signals that are not longer than the overlap get one padded chunk.
        return max(1, -(-(length - self.overlap) // step))


class Chunk:
    """
    Class for reshaping the 'x' tensor within a batch.

    Parameters
    ----------
    n : int
        The size to reshape the 'x' tensor.

    Expected Input Shapes
    ---------------------
    batch: Dict[str, Any]
        - 'x': torch.Tensor of shape (..., length). Values after the last multiple of n are dropped.

    Methods
    -------
    __call__(batch: Dict[str, Any]) -> Dict[str, Any]:
        Reshapes the 'x' tensor in the batch.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import Chunk
    >>> Chunk(n=4)({"x": torch.arange(10).reshape(1, 10)})["x"]
    tensor([[0, 1, 2, 3],
            [4, 5, 6, 7]])
    """

    def __init__(self, n: int):
        self.n = n

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "x" not in batch:
            raise KeyError("Batch must contain 'x' key.")

        x = batch["x"]

        if not isinstance(x, torch.Tensor):
            raise TypeError("'x' must be a torch.Tensor.")

        if x.dim() < 2:
            raise ValueError("'x' tensor must have at least 2 dimensions.")

        modulo = x.shape[-1] % self.n
        if modulo != 0:
            x = x[..., :-modulo]
        x = x.reshape(-1, self.n)

        batch["x"] = x
        return batch


class HotEncoder:
    """
    Class for converting labels to one-hot encoded format.

    Parameters
    ----------
    n_cls : int
        Number of classes for one-hot encoding. Negative labels, such as -1, become zeros with a
        warning.

    Expected Input Shapes
    ---------------------
    batch: Dict[str, Any]
        - 'y': torch.Tensor of shape (batch_size,) or (batch_size, ...)

    The result is added as 'y_hot'. Inside of CollateBase, add 'y_hot' to y_key, or it stays a list of tensors.
    CollateBase removes axes of size 1, such as that of a single class.

    Methods
    -------
    __call__(batch: Dict[str, Any]) -> Dict[str, Any]:
        Applies one-hot encoding to the labels in the batch.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import HotEncoder
    >>> HotEncoder(n_cls=3)({"y": torch.tensor([0, 2])})["y_hot"]
    tensor([[1., 0., 0.],
            [0., 0., 1.]])
    """

    def __init__(self, n_cls: int):
        if n_cls <= 0:
            raise ValueError("Number of classes 'n_cls' must be positive.")
        self.n_cls = n_cls

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "y" not in batch:
            raise KeyError("Batch must contain 'y' key.")

        y = batch["y"]

        y = y.long()
        ignored = y < 0
        hot = torch.eye(self.n_cls, device=y.device)[y.masked_fill(ignored, 0)]
        if ignored.any():
            warnings.warn("HotEncoder encodes negative labels as zeros.")
            hot[ignored] = 0
        batch["y_hot"] = hot

        return batch


class SignalFilter:
    """
    Class for filtering signals within a batch.

    Parameters
    ----------
    fs : float
        Sampling frequency of the signal.
    method : str
        Filtering method to apply. Options are 'bandpass', 'bandstop', 'lowpass', 'highpass'.
    lowcut : float, optional
        Low cut-off frequency for bandpass and bandstop filters.
    highcut : float, optional
        High cut-off frequency for bandpass and bandstop filters.
    cutoff : float, optional
        Cut-off frequency for lowpass and highpass filters.

    Expected Input Shapes
    ---------------------
    batch: Dict[str, Any]
        - 'x': torch.Tensor of shape (sequence_length,) or (batch_size, sequence_length)

    Each signal is filtered on its own. The shape stays the same, except that a single signal always
    has the shape (1, sequence_length) afterwards.

    Methods
    -------
    __call__(batch: Dict[str, Any]) -> Dict[str, Any]:
        Applies the specified filter to the signals in the batch.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import SignalFilter
    >>> time = torch.arange(1000) / 250  # 4 seconds, 250 samples per second
    >>> slow, fast = torch.sin(2 * torch.pi * 2 * time), torch.sin(2 * torch.pi * 60 * time)
    >>> smooth = SignalFilter(fs=250, method="lowpass", cutoff=20)({"x": slow + fast})["x"]
    >>> smooth.shape
    torch.Size([1, 1000])
    >>> bool((smooth[0] - slow)[100:-100].abs().max() < 0.05)
    True
    """

    def __init__(self, fs: float, method: str, lowcut: float = None, highcut: float = None, cutoff: float = None):
        self.fs = fs
        self.method = method
        self.lowcut = lowcut
        self.highcut = highcut
        self.cutoff = cutoff

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "x" not in batch:
            raise KeyError("Batch must contain 'x' key.")

        x = batch["x"]

        if not isinstance(x, torch.Tensor):
            raise TypeError("'x' must be a torch.Tensor.")

        if x.dim() < 1:
            raise ValueError("'x' tensor must have at least 1 dimension.")

        nyq = self.fs / 2
        if x.squeeze().dim() < 2:
            x = x.squeeze()  # a single signal, also one of shape (sequence_length, 1)
        elif x.shape[-1] == 1:
            x = x.squeeze(-1)
        x_np = np.atleast_2d(x.cpu().numpy())
        length = x_np.shape[-1]
        if x_np.size == 0:
            batch["x"] = torch.zeros(x_np.shape, device=x.device)
            return batch

        if self.method == "bandpass":
            if self.lowcut is None or self.highcut is None:
                raise ValueError("Lowcut and highcut frequencies must be specified for bandpass filter.")
            b, a = signal.butter(2, [self.lowcut / nyq, self.highcut / nyq], btype="bandpass")
        elif self.method == "bandstop":
            if self.lowcut is None or self.highcut is None:
                raise ValueError("Lowcut and highcut frequencies must be specified for bandstop filter.")
            b, a = signal.butter(2, [self.lowcut / nyq, self.highcut / nyq], btype="bandstop")
        elif self.method == "lowpass":
            if self.cutoff is None:
                raise ValueError("Cutoff frequency must be specified for lowpass filter.")
            b, a = signal.butter(2, self.cutoff / nyq, btype="low")
        elif self.method == "highpass":
            if self.cutoff is None:
                raise ValueError("Cutoff frequency must be specified for highpass filter.")
            b, a = signal.butter(2, self.cutoff / nyq, btype="high")
        else:
            raise ValueError(
                f"Invalid method: {self.method}. Choose from 'bandpass', 'bandstop', 'lowpass', 'highpass'."
            )

        # Apply filter with padding to minimize edge effects
        try:
            x_filtered = signal.filtfilt(b, a, np.concatenate([x_np] * 3, axis=-1), axis=-1, method="gust")
            # Remove padding
            x_filtered = x_filtered[..., length : 2 * length]
        except Exception as e:
            logger.error(f"Error during filtering: {e}")
            raise TypeError(f"Error during filtering: {e}") from e

        # Convert back to torch.Tensor and preserve device
        batch["x"] = torch.tensor(x_filtered.copy(), dtype=torch.float32, device=x.device)

        return batch


class Spliter:
    """
    Class for splitting signals within a batch with overlapping.

    Parameters
    ----------
    chunk_size : int, default=2560
        The size of each chunk after splitting.
    overlapped : int, default=0
        The number of overlapping samples between adjacent segments.

    Expected Input Shapes
    ---------------------
    batch: Dict[str, Any]
        - 'x': torch.Tensor of shape (sequence_length,)

    Methods
    -------
    __call__(batch: Dict[str, Any]) -> Dict[str, Any]:
        Splits the signal in the batch with the specified overlap.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import Spliter
    >>> batch = {"x": torch.arange(10.0).reshape(1, 10), "y": torch.zeros(1, 10), "fn": "a.wav"}
    >>> Spliter(chunk_size=4, overlapped=1)(batch)["x"]
    tensor([[0., 1., 2., 3.],
            [3., 4., 5., 6.],
            [6., 7., 8., 9.]])
    """

    def __init__(self, chunk_size: int = 2560, overlapped: int = 0):
        self.chunk_size = chunk_size
        self.overlapped = overlapped

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "x" not in batch:
            raise KeyError("Batch must contain 'x' key.")

        x = batch["x"]

        if not isinstance(x, torch.Tensor):
            raise TypeError("'x' must be a torch.Tensor.")

        if x.dim() < 1:
            raise ValueError("'x' tensor must have at least 1 dimension.")

        raw_data = x.squeeze() if x.numel() != 1 else x.reshape(1)

        # Calculate step size
        step = self.chunk_size - self.overlapped
        if step <= 0:
            raise ValueError("overlapped must be less than chunk_size.")

        total_length = len(raw_data)
        if total_length < self.chunk_size:
            padding_length = self.chunk_size - total_length
        else:
            padding_length = -(total_length - self.chunk_size) % step
        if padding_length:
            raw_data = F.pad(raw_data.unsqueeze(0), (0, padding_length), mode="replicate").squeeze(0)

        # Unfold to create chunks
        splited = raw_data.unfold(dimension=0, size=self.chunk_size, step=step)

        # Update 'x' with splitted chunks, which do not share memory with each other or the input
        batch["x"] = splited.clone()

        return batch


class SignalScaler:
    """
    Class for scaling each signal within a batch to values from 0 to 1.

    Constant signals become 0.

    Parameters
    ----------
    None

    Expected Input Shapes
    ---------------------
    batch: Dict[str, Any]
        - 'x': torch.Tensor of shape (sequence_length,) or (batch_size, sequence_length). It keeps its shape.
          A signal of shape (sequence_length, 1) becomes (sequence_length,).

    NaN stays NaN and does not affect other values. Infinite values raise ValueError.

    Methods
    -------
    __call__(batch: Dict[str, Any]) -> Dict[str, Any]:
        Applies MinMax scaling to the signals in the batch.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.data import SignalScaler
    >>> SignalScaler()({"x": torch.tensor([[0.0, 5.0, 10.0], [-1.0, 1.0, 3.0]])})["x"]
    tensor([[0.0000, 0.5000, 1.0000],
            [0.0000, 0.5000, 1.0000]])
    """

    def __init__(self):
        self.scaler = MinMaxScaler()

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if "x" not in batch:
            raise KeyError("Batch must contain 'x' key.")

        x = batch["x"]

        if not isinstance(x, torch.Tensor):
            raise TypeError("'x' must be a torch.Tensor.")

        if not 1 <= x.dim() <= 2:
            raise ValueError("'x' tensor must have 1 or 2 dimensions.")

        x_np = x.cpu().numpy()
        if x_np.shape[-1] == 1:
            x_np = x_np.reshape(-1)
        # The scaler works per column.
        scaled = self.scaler.fit_transform(np.atleast_2d(x_np).T).T
        batch["x"] = torch.tensor(scaled.reshape(x_np.shape), dtype=torch.float32, device=x.device)

        return batch
