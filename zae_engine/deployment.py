"""Export trained models, so that they run without PyTorch and zae-engine."""

import copy
import inspect
import json
import logging
import os
import tempfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils._pytree import tree_leaves

Inputs = Union[Tensor, Sequence[Tensor], Mapping[str, Tensor]]

# A single file of Protobuf cannot be larger than 2 GB. Larger models keep their weights in a second file.
_SINGLE_FILE_LIMIT = 1_800_000_000


def _original(model: nn.Module) -> nn.Module:
    """Return the model inside the wrappers of DistributedDataParallel and torch.compile."""
    while True:
        if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


def _named(model: nn.Module, inputs: Inputs) -> Dict[str, Tensor]:
    """Return the inputs with the names of the arguments of ``forward``."""
    if isinstance(inputs, Mapping):
        named = dict(inputs)
    else:
        values = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
        parameters = inspect.signature(model.forward).parameters.values()
        names = [p.name for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if len(values) > len(names):
            raise ValueError(f"forward has the arguments {names}, but {len(values)} inputs were given.")
        named = dict(zip(names, values))
    if not named or not all(isinstance(value, Tensor) for value in named.values()):
        raise TypeError("inputs must be a tensor, a sequence of tensors, or a dictionary of tensors.")
    return {name: value.detach().cpu() for name, value in named.items()}


def _outputs(result: Any) -> List[Tensor]:
    return [leaf for leaf in tree_leaves(result) if isinstance(leaf, Tensor)]


def _default_names(result: Any, inputs: Dict[str, Tensor]) -> List[str]:
    """Return the keys of a dictionary of tensors, or numbered names."""
    if isinstance(result, Mapping):
        tensors = [str(key) for key, value in result.items() if isinstance(value, Tensor)]
        if tensors and len(tensors) == len(_outputs(result)):
            return [f"output_{name}" if name in inputs else name for name in tensors]
    count = len(_outputs(result))
    return ["output"] if count == 1 else [f"output_{i}" for i in range(count)]


def _precision_hint(model: nn.Module, tensors: Sequence[Tensor]) -> str:
    kinds = {v.dtype for v in (*model.parameters(), *model.buffers(), *tensors) if v.is_floating_point()}
    others = sorted(str(kind) for kind in kinds - {torch.float32})
    if not others:
        return ""
    return f" The model uses {', '.join(others)}, which ONNX Runtime supports only in part. Export model.float()."


def _other_batch_sizes(inputs: Dict[str, Tensor], axes: Dict[str, Dict[int, str]]) -> List[Dict[str, Tensor]]:
    """Return the inputs with one sample, and with one sample more, if the batch size may change."""
    batch = next((names[0] for names in axes.values() if 0 in names), None)
    batched = [name for name in inputs if batch is not None and axes[name].get(0) == batch]
    if not batched:
        return []
    single = {**inputs, **{name: inputs[name][:1] for name in batched}}
    more = {**inputs, **{name: torch.cat([inputs[name], inputs[name][:1]]) for name in batched}}
    return [single, more]


def _compare(model: nn.Module, path: Path, cases: List[Dict[str, Tensor]], names, atol: float, rtol: float) -> float:
    """Run the file and the model with the same inputs. Return the largest difference."""
    import onnxruntime

    try:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as e:
        hint = _precision_hint(model, list(cases[0].values()))
        raise RuntimeError(f"ONNX Runtime cannot run the exported model.{hint} Its message: {e}") from e
    # An input that does not change the result is not part of the file.
    used = {value.name for value in session.get_inputs()}
    largest = 0.0
    for inputs in cases:
        shapes = {name: tuple(value.shape) for name, value in inputs.items()}
        with torch.no_grad():
            expected = [value.numpy() for value in _outputs(model(**inputs))]
        try:
            found = session.run(None, {name: value.numpy() for name, value in inputs.items() if name in used})
        except Exception as e:
            raise RuntimeError(f"The exported model cannot run inputs of the shapes {shapes}: {e}") from e
        for name, a, b in zip(names, found, expected, strict=True):
            if a.shape != b.shape:
                raise RuntimeError(f"For {shapes}, {name} has the shape {a.shape} instead of {b.shape}.")
            a, b = a.astype(np.float64), b.astype(np.float64)
            if not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
                with torch.no_grad():
                    again = [value.numpy().astype(np.float64) for value in _outputs(model(**inputs))]
                if not np.allclose(again[names.index(name)], b, rtol=rtol, atol=atol, equal_nan=True):
                    raise RuntimeError(f"{name} is random, so it cannot be checked. Export a model without this part.")
                raise RuntimeError(f"{name} differs from PyTorch by up to {np.nanmax(np.abs(a - b)):.2g} for {shapes}.")
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            largest = max(largest, float(np.abs(a - b)[~same].max(initial=0.0)))
    return largest


def export_onnx(
    model: nn.Module,
    inputs: Inputs,
    path: Union[str, os.PathLike],
    *,
    dynamic_axes: Optional[Mapping[str, Mapping[int, str]]] = None,
    output_names: Optional[Sequence[str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    check_inputs: Sequence[Inputs] = (),
    atol: float = 1e-4,
    rtol: float = 1e-3,
    opset_version: Optional[int] = None,
) -> float:
    """
    Write a model to an ONNX file and check that it computes the same as in PyTorch.

    The file is run with ONNX Runtime on the CPU, with the example inputs, with other batch sizes and with
    `check_inputs`. It is only written to `path` if all results agree. The model itself does not change. A copy of it
    is exported in evaluation mode.

    Needs ``pip install "zae-engine[onnx]"``.

    .. versionadded:: 0.10.0

    Parameters
    ----------
    model : nn.Module
        The model, on any device. DistributedDataParallel and torch.compile are removed.
    inputs : Tensor, sequence or mapping of Tensor
        Example inputs. Use a dictionary to name the arguments of ``forward``. The inputs of the file have these names.
    path : str or path
        File to write. An existing file is replaced. For models above 1.8 GB, the weights are written to a second file
        with the additional ending ``.data``, which has to stay in the same folder.
    dynamic_axes : mapping, optional
        Axes that may have another size than in the example, as ``{input: {axis: name}}``. Axes with the same name
        always have the same size. Default: only the batch size, axis 0 of every input
    output_names : sequence of str, optional
        Names of the outputs, in the order in which the model returns them. Default: the keys if the model returns a
        dictionary, otherwise "output", or "output_0", "output_1" and so on
    metadata : mapping, optional
        What a user of the file has to know, such as preprocessing or class names. Every value is stored as JSON.
    check_inputs : sequence, optional
        Further inputs to compare. Use them for all sizes that you allow with `dynamic_axes`.
    atol, rtol : float
        Allowed absolute and relative difference between both results.
    opset_version : int, optional
        ONNX version of the operators. Default: the choice of PyTorch

    Returns
    -------
    float
        The largest absolute difference that was found.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.deployment import export_onnx
    >>> model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.ReLU())
    >>> difference = export_onnx(model, torch.randn(1, 4), "model.onnx")
    >>> difference < 1e-4
    True
    """
    missing = [name for name in ("onnx", "onnxscript", "onnxruntime") if find_spec(name) is None]
    if missing:
        raise ImportError(f'{", ".join(missing)} not found. Install with pip install "zae-engine[onnx]".')

    # Values are converted first, so that a mistake is found before the long part.
    notes = {str(key): json.dumps(value, ensure_ascii=False) for key, value in (metadata or {}).items()}
    model = copy.deepcopy(_original(model))
    for module in model.modules():
        for name, child in module._modules.items():
            module._modules[name] = child if child is None else _original(child)
        if hasattr(module, "_known_sizes"):
            module._known_sizes = {}
    model.cpu().eval()
    named = _named(model, inputs)
    if dynamic_axes is None:
        axes = {name: {0: "batch"} if value.ndim else {} for name, value in named.items()}
    else:
        unknown = set(dynamic_axes) - set(named)
        if unknown:
            raise ValueError(f"dynamic_axes names {sorted(unknown)}, but the inputs are {list(named)}.")
        axes = {name: dict(dynamic_axes.get(name, {})) for name in named}
    # PyTorch would treat a size of 1 as fixed.
    if any(0 in names and named[name].shape[0] == 1 for name, names in axes.items()):
        named = _other_batch_sizes(named, axes)[1]

    with torch.no_grad():
        result = model(**named)
    count, own_names = len(_outputs(result)), _default_names(result, named)
    names = list(output_names or own_names)
    if len(names) != count:
        raise ValueError(f"The model has {count} outputs, but output_names has {len(names)}.")
    if names != own_names and set(names) == set(own_names):
        raise ValueError(f"The model returns {own_names} in this order, but output_names is {names}.")
    if any(value.dtype == torch.bfloat16 for value in (*named.values(), *_outputs(result))):
        raise ValueError("ONNX Runtime has no inputs and outputs in bfloat16. Export model.float() with float inputs.")

    loggers = [logging.getLogger(name) for name in ("onnxscript", "onnx_ir")]
    levels = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(logging.WARNING)
        program = torch.onnx.export(
            model,
            kwargs=named,
            input_names=list(named),
            output_names=names,
            dynamic_shapes=axes,
            opset_version=opset_version,
            dynamo=True,
            verbose=False,
        )
    except torch.onnx.OnnxExporterError as e:
        reason = str(e.__cause__ or e).strip()
        raise RuntimeError(f"PyTorch could not export the model: {reason}") from e
    finally:
        for logger, level in zip(loggers, levels):
            logger.setLevel(level)
    program.model.metadata_props.update(notes)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = sum(value.nbytes for value in (*model.parameters(), *model.buffers()))
    cases = [named, *_other_batch_sizes(named, axes), *(_named(model, value) for value in check_inputs)]
    # Same folder as the result, so that moving the files does not copy them.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".onnx-", ignore_cleanup_errors=True) as folder:
        draft = Path(folder) / path.name
        program.save(draft, external_data=size > _SINGLE_FILE_LIMIT)
        difference = _compare(model, draft, cases, names, atol, rtol)
        for file in sorted(Path(folder).iterdir(), key=lambda file: file == draft):  # the main file last
            os.replace(file, path.parent / file.name)
    return difference
