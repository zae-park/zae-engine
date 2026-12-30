import os
import time

import nibabel.arrayproxy
from PIL import Image
import urllib.request
from urllib.parse import urlsplit
import math
import warnings
from typing import Union, Tuple
from io import BytesIO

import wfdb
import numpy as np
import nibabel as nib
from importlib.resources import files

IMAGE_FORMAT = ["png", "jpg", "jpeg", "gif", "tif", "tiff"]
_IMAGE_DECODERS = ["PNG", "JPEG", "GIF", "TIFF"]


def _validate_image_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Image URL must be HTTP(S) without embedded credentials.")


class _ImageRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_image_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def image_from_url(
    url: str,
    save_dst: str = None,
    *,
    max_bytes: int = 32 * 1024 * 1024,
    max_pixels: int = 40_000_000,
    timeout: float = 15.0,
) -> Union[None, Image.Image]:
    """
    Download and validate a single-frame image from a caller-trusted HTTP(S) URL.

    Only PNG, JPEG, GIF and TIFF are accepted, with byte and pixel limits.
    Saving preserves the validated original bytes, not an extension-based
    conversion. This is not an SSRF sandbox; do not expose arbitrary URL
    fetching to untrusted web clients.

    Parameters
    ----------
    url : str
        Caller-trusted HTTP(S) image URL.
    save_dst : str, optional
        Destination file path. If omitted, return the decoded image.
    max_bytes : int, optional
        Maximum compressed download size (default 32 MiB).
    max_pixels : int, optional
        Maximum decoded image width times height (default 40 million).
    timeout : float, optional
        Positive network socket timeout in seconds (default 15).

    Returns
    -------
    None or Image.Image
        None if saved to a file, otherwise a loaded Pillow image.

    Raises
    ------
    AssertionError
        If destination extension is not supported.
    ValueError
        If URL, resource limits, dimensions, frame count or 32-bit pixel values are invalid.

    Examples
    --------
    >>> image_from_url('https://example.com/image.png', 'downloaded_image.png')
    >>> img = image_from_url('https://example.com/image.png')
    """
    _validate_image_url(url)
    if type(max_bytes) is not int or max_bytes <= 0 or type(max_pixels) is not int or max_pixels <= 0:
        raise ValueError("Image byte and pixel limits must be positive integers.")
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("HTTP timeout must be positive and finite.")
    if save_dst is not None:
        ext = os.path.splitext(save_dst)[-1][1:].lower()
        if ext not in IMAGE_FORMAT:
            raise AssertionError(f'Invalid extension. Expect one of {IMAGE_FORMAT}, but receive "{ext}".')

    opener = urllib.request.build_opener(_ImageRedirectHandler())
    with opener.open(url, timeout=timeout) as response:
        _validate_image_url(response.geturl())
        img_data = response.read(max_bytes + 1)
    if len(img_data) > max_bytes:
        raise ValueError("Image download exceeds max_bytes.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        image = Image.open(BytesIO(img_data), formats=_IMAGE_DECODERS)
        try:
            if image.width * image.height > max_pixels:
                raise ValueError("Image dimensions exceed max_pixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Multi-frame images are not supported by image_from_url.")
            image.load()
            # Pillow has no fix for CVE-2026-137940 yet: ImageMath crashes the process when
            # it divides INT32_MIN by -1. Do not hand such pixels to callers.
            if image.mode == "I" and image.getextrema()[0] == -(2**31):
                raise ValueError("32-bit integer images containing INT32_MIN are not supported.")
        except BaseException:
            image.close()
            raise
    if save_dst is None:
        return image
    try:
        # Imported here, because the trainer is only needed for this helper.
        from ..trainer._checkpoint import atomic_path

        with atomic_path(save_dst) as temporary, open(temporary, "wb") as stream:
            stream.write(img_data)
    finally:
        image.close()
    return None


def example_ecg(beat_idx: int = None) -> Tuple[np.ndarray, ...]:
    """
    Load a 10-second ECG recording and annotation from LUDB dataset [1], which has a sampling frequency of 250Hz.

    The '*.zae' file in package contains QRS complex information from raw data[1] and beat locations via algorithm.
    If the argument 'beat_idx' is None (default), the function returns the 10-second recording and label sequence.
    If 'beat_idx' is specified, the function returns the segment of the recording, the location, and the symbol of beat.

    Parameters
    ----------
    beat_idx : int, optional
        The index of the beat in the data.
        The value cannot be greater than the maximum index of beats in the data (12).
        If this parameter is not specified, the function returns the 10-second data.

    Returns
    -------
    signal : np.ndarray
        The 10-second ECG recording, or its segment around the beat if 'beat_idx' is specified.
    label : np.ndarray or int
        The label of each sample of the recording. If 'beat_idx' is specified, the location of the beat in the segment.
    symbol : str
        The type of the beat, such as 'N'. Only returned if 'beat_idx' is specified.

    Examples
    --------
    >>> from zae_engine.utils import example_ecg
    >>> signal, label = example_ecg()
    >>> signal.shape, label.shape
    ((2500,), (2500,))
    >>> segment, location, symbol = example_ecg(beat_idx=0)
    >>> symbol
    'N'

    References
    ----------
    .. [1]  Kalyakulina, A., Yusipov, I., Moskalenko, V., et al.
            Lobachevsky University Electrocardiography Database (version 1.0.0). PhysioNet. (2020).
            https://doi.org/10.13026/qweb-sr17.
    """
    lookup = {"N": 1, "A": 2}

    ex_path = os.path.join(os.path.dirname(__file__), "__sample/sample_data")
    recording = wfdb.rdsamp(ex_path, return_res=32)[0].squeeze()  # nd-array, [2500, ]
    anno = wfdb.rdann(ex_path, "zae")
    samp, sym = anno.sample.tolist(), anno.symbol
    if sym[0] != "*":
        samp.insert(0, 0)
        sym.insert(0, "*")
    # if sym[-1] != "*":
    #     samp.append(2499)
    #     sym.append("*")

    assert len(sym) == len(samp), "The length of samples and symbols is not matched. The annotation file is insane."
    assert len(sym) % 3 == 0, "Invalid symbol. Please check out the first & last symbol of annotation."

    n_qrs = len(sym) // 3  # The number of QRS complexes.
    if beat_idx is None:
        label = np.zeros_like(recording, dtype=np.int32)
        for i_qrs in np.arange(len(sym))[1::3]:
            label[samp[i_qrs - 1] : samp[i_qrs + 1]] = lookup[s] if (s := sym[i_qrs]) in lookup.keys() else 3
        return recording, label
    else:
        assert beat_idx < n_qrs, f"The maximum value os beat_idx is {n_qrs}. But {beat_idx} was provided."
        qrs_chunk = recording[samp[3 * beat_idx] : samp[3 * beat_idx + 2]]
        sym = sym[3 * beat_idx + 1]
        qrs_loc = samp[3 * beat_idx + 1] - samp[3 * beat_idx]
        return qrs_chunk, qrs_loc, sym


def example_mri() -> nibabel.arrayproxy.ArrayProxy:
    """
    Load a 4D MRI scan .

    This function loads an MRI scan stored in a NIfTI file ('.nii.gz') and returns the image data as an ArrayProxy object.
    The MRI scan is expected to be a 4-dimensional array.

    Parameters
    ----------
    None

    Returns
    -------
    nibabel.arrayproxy.ArrayProxy
        The 4-dimensional MRI scan data as an ArrayProxy object. The dimensions represent:
        - Frequency encoding
        - Phase encoding
        - Slice
        - Complex component (real and imaginary)

    Notes
    -----
    This function uses the sample file distributed with nibabel.
    The NIfTI file format is commonly used for storing MRI data, and this function uses the nibabel library to read it.
    If the 'get_fdata' method is available in the loaded object, the function returns the image data directly from
    the data object.

    Examples
    --------
    >>> from zae_engine.utils import example_mri
    >>> example_mri().shape
    (128, 96, 24, 2)

    References
    ----------
    The NIfTI file format: https://nifti.nimh.nih.gov/nifti-1
    The nibabel library documentation: https://nipy.org/nibabel/
    """
    example_path = files("nibabel") / "tests" / "data" / "example4d.nii.gz"
    proxy = nib.load(example_path)
    if "get_fdata" in proxy.__dir__():
        return proxy.dataobj
