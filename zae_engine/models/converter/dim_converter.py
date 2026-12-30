import inspect
import re
import warnings
from copy import deepcopy
from typing import Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

WeightPolicy = Union[None, str, Callable[[torch.Tensor, Tuple[int, ...]], torch.Tensor]]

_LINEAR_MODES = {1: "linear", 2: "bilinear", 3: "trilinear"}
_PADDINGS = (
    nn.modules.padding._ConstantPadNd,
    nn.modules.padding._CircularPadNd,
    nn.modules.padding._ReflectionPadNd,
    nn.modules.padding._ReplicationPadNd,
)
# Layers for images that have no counterpart in other dimensions, although their names do not show it.
_IMAGE_ONLY = (nn.PixelShuffle, nn.PixelUnshuffle, nn.Fold, nn.Unfold)


def _by_dimension(*names: str) -> dict:
    return {
        getattr(nn, f"{name}{n}d"): getattr(nn, f"{name}{n + 1}d")
        for name in names
        for n in (1, 2)
        if hasattr(nn, f"{name}{n}d") and hasattr(nn, f"{name}{n + 1}d")
    }


class DimConverter:
    """
    Convert the layers of a model between one, two and three spatial dimensions.

    By default only the structure is converted: replaced layers have new random weights. A weight policy derives
    them from the original weights instead. Either way, a converted model is not equivalent to the original one.
    Validate or train it for its new task.

    Only layers are converted. Operations inside of ``forward`` that expect a number of dimensions, such as
    ``x.mean((2, 3))`` or ``F.interpolate(mode="bilinear")``, cannot be detected. Run the converted model once.

    Parameters
    ----------
    model : nn.Module
        The model to convert. It is not changed.

    Attributes
    ----------
    correction_map : dict
        Layer types of n dimensions and their counterparts with n + 1 dimensions. Extend it in a subclass to
        support other layers, whose attributes must have the names of their constructor arguments.
    unsupported : dict
        After ``convert``, names of layers that were left unchanged although they depend on the number of
        dimensions, with the reasons.
    module_dict, new_module_dict : dict
        Convertible layers of the model, and their replacements in the last conversion.
    layer_dict, param_dict : dict
        Convertible layers with parameters, and all parameters of the model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.converter import DimConverter
    >>> from zae_engine.models.foundations import resnet18
    >>> converter = DimConverter(resnet18())
    >>> model = converter.convert("2d -> 1d")  # new random weights
    >>> model(torch.randn(2, 3, 256)).shape
    torch.Size([2, 1000])
    >>> summed = converter.convert("2d -> 1d", weights="sum")  # derived from the original weights
    """

    correction_map = {
        **_by_dimension("Conv", "ConvTranspose"),
        **_by_dimension("MaxPool", "AvgPool", "LPPool", "MaxUnpool", "AdaptiveMaxPool", "AdaptiveAvgPool"),
        **_by_dimension("BatchNorm", "InstanceNorm", "Dropout"),
        **_by_dimension("ConstantPad", "ZeroPad", "CircularPad", "ReflectionPad", "ReplicationPad"),
    }  # default is expand mode

    def __init__(self, model: nn.Module):
        self.model = model
        self.module_dict = {}
        self.new_module_dict = {}
        self.unsupported: Dict[str, str] = {}
        self.layer_dict, self.param_dict = self.find_convertable(model)

    def find_convertable(self, model: nn.Module) -> tuple[dict, dict]:
        """
        Find dimension-convertable layers in the given model.

        Parameters
        ----------
        model : nn.Module
            The PyTorch model to be analyzed.

        Returns
        -------
        tuple[dict, dict]
            Convertible layers with a weight or bias by name, and all parameters by name.
        """
        types = {*self.correction_map, *self.correction_map.values()}
        self.module_dict = {
            name: module for name, module in model.named_modules(remove_duplicate=False) if type(module) in types
        }
        layer_dict = {name: m for name, m in self.module_dict.items() if any(True for _ in m.parameters(False))}
        return layer_dict, dict(model.named_parameters())

    def dim_correction(self, reduce: bool):
        """
        Create replacements for all convertible layers in new_module_dict, one dimension lower or higher.

        ``convert`` does not need this method. It converts layers of the given dimension only.

        Parameters
        ----------
        reduce : bool
            Whether to reduce the dimensionality (e.g., 2D to 1D) or expand it (e.g., 1D to 2D).
        """
        self.new_module_dict = {}
        for name, module in self.module_dict.items():
            target = self._target(type(module), -1 if reduce else 1)
            if target is not None:
                self.new_module_dict[name] = self._build(module, target, -1 if reduce else 1, -1)

    @staticmethod
    def const_getter(conv_module: nn.Module, reduce: Optional[bool] = None) -> dict:
        """
        Return the constants of a layer, with one spatial value less or more.

        Parameters
        ----------
        conv_module : nn.Module
            The layer to read.
        reduce : bool, optional
            Whether to remove the last spatial value or to repeat it. If None (default), nothing changes.

        Returns
        -------
        dict
            A dictionary of adjusted constants.
        """
        const = {k: conv_module.__dict__[k] for k in conv_module.__constants__}
        if reduce is not None:
            const = {k: _resize(v, -1 if reduce else 1, -1) if isinstance(v, tuple) else v for k, v in const.items()}
        return const

    def apply_new_dict(self, base_module: nn.Module, name: str, module: nn.Module):
        """
        Replace a layer of a model.

        Parameters
        ----------
        base_module : nn.Module
            The model that contains the layer.
        name : str
            The name of the layer, such as "body.0.conv1".
        module : nn.Module
            The new layer.
        """
        parent, _, child = name.rpartition(".")
        base_module.get_submodule(parent).add_module(child, module)

    def convert(self, pattern: str, *, weights: WeightPolicy = None, axis: int = -1, strict: bool = False) -> nn.Module:
        """
        Return a converted copy of the model.

        Parameters
        ----------
        pattern : str
            The dimensions, such as "2d -> 1d" or "1d -> 3d". Layers of other dimensions stay as they are.
        weights : None, str or callable, optional
            How replaced layers get their weights. Parts that need no conversion always keep theirs.

            - None (default): New random weights.
            - "inflate": For more dimensions. Repeats a kernel along the new axis and divides it by its size there.
            - "sum": For fewer dimensions. Sums a kernel over the removed axis. The reverse of "inflate".
            - "center": For both. Puts a kernel in the middle of the new axis, or takes the middle of the removed one.
            - callable: ``policy(weight, shape)`` returns the new weight of the given shape for each kernel.

            With "inflate" and "sum", an input that is constant along that axis gives the same output as before,
            except near borders that are padded. There are two exceptions. LPPool adds up values, so its output depends
            on the size of the kernel. Transposed convolutions with a stride give the average over that axis with "sum",
            if the kernel is not smaller than the stride there.
            With "inflate" their stride has to divide the kernel size, and must not share a factor with the dilation.
            Biases and the values of normalization layers are copied by every policy. Buffers that were added to a
            layer are always kept as they are.
        axis : int, optional
            The spatial axis that is removed or added, counted without batch and channels. Default is -1, the last.
            Sizes of a new axis are copied from its neighbor. Use 0 for a time axis before height and width.
        strict : bool, optional
            Whether to raise an error instead of a warning if layers are not supported. Default is False.

        Returns
        -------
        nn.Module
            The converted copy, on the same devices and with the same types, modes and frozen parameters.

        Raises
        ------
        ValueError
            If an argument is invalid, or ``strict`` is set and layers are not supported.
        """
        match = re.fullmatch(r"\s*([123])d\s*->\s*([123])d\s*", pattern, re.IGNORECASE)
        if match is None:
            raise ValueError(f"Invalid pattern {pattern!r}. Use a pattern such as '2d -> 1d'.")
        source, target = map(int, match.groups())
        steps = target - source
        allowed = ("center", "inflate") if steps > 0 else ("center", "sum")
        if steps and weights is not None and not callable(weights) and weights not in allowed:
            raise ValueError(f"Invalid weights {weights!r} for {pattern!r}. Use None, {allowed} or a function.")
        smallest = min(source, target) + 1  # axes in the step with the fewest
        if steps and not -smallest <= axis < smallest:
            raise ValueError(f"Axis {axis} does not exist in every step of {pattern!r}.")

        new_model = deepcopy(self.model)
        self.new_module_dict, self.unsupported = {}, {}
        if not steps:
            return new_model

        converted, parameters, found = {}, {}, False
        for name, module in list(new_model.named_modules(remove_duplicate=False)):
            if ".parametrizations." in f".{name}.":
                continue  # reported with its layer
            if id(module) not in converted:
                new_type, reason = self._plan(module, source, steps)
                if reason:
                    self.unsupported[name] = reason
                found = found or bool(new_type or reason)
                new = self._build(module, new_type, steps, axis) if new_type else None
                if new is not None:
                    self._transfer(module, new, weights, steps, axis, parameters)
                converted[id(module)] = new
            if converted[id(module)] is not None:
                self.new_module_dict[name] = converted[id(module)]

        if self.unsupported:
            details = "; ".join(f"{name or 'the model'}: {reason}" for name, reason in self.unsupported.items())
            if strict:
                raise ValueError(f"Layers are not supported by {pattern!r}. {details}")
            warnings.warn(f"DimConverter left layers unchanged. {details}", stacklevel=2)
        elif not found:
            warnings.warn(f"DimConverter found no {source}d layer to convert.", stacklevel=2)

        if "" in self.new_module_dict:
            return self.new_module_dict[""]
        for name, module in self.new_module_dict.items():
            self.apply_new_dict(new_model, name, module)
        return new_model

    def _target(self, cls: type, steps: int) -> Optional[type]:
        """The counterpart of a layer type, or None."""
        mapping = self.correction_map if steps > 0 else {v: k for k, v in self.correction_map.items()}
        for _ in range(abs(steps)):
            cls = mapping.get(cls)
        return cls

    def _plan(self, module: nn.Module, source: int, steps: int) -> Tuple[Optional[type], Optional[str]]:
        """The new type of a layer, or the reason why it needs one but has none, or neither."""
        cls = type(module)
        kind = cls.__name__
        if cls is nn.Upsample:
            sizes = [len(v) for v in (module.size, module.scale_factor) if isinstance(v, (tuple, list))]
            if module.mode == "bicubic":
                return None, "Upsample supports bicubic for 2d only"
            of_source = module.mode == _LINEAR_MODES[source] or (module.mode.startswith("nearest") and sizes)
            return (cls if of_source and all(n == source for n in sizes) else None), None
        if isinstance(module, _IMAGE_ONLY):
            return None, (f"{kind} exists for 2d only" if source == 2 else None)
        if isinstance(module, nn.LayerNorm):
            return None, (f"{kind} over {module.normalized_shape}" if len(module.normalized_shape) > source else None)

        known = {*self.correction_map, *self.correction_map.values()}
        base = next((c for c in cls.__mro__ if c in known), cls)
        name = re.search(r"([123])d$", base.__name__, re.IGNORECASE)
        parameters = dict(module.named_parameters(recurse=False))
        if name is not None and int(name[1]) != source:
            return None, None
        if cls in known:
            target = self._target(cls, steps)
            if target is None:
                return None, (f"{kind} has no counterpart" if name else None)
            if not set(parameters) <= {"weight", "bias"}:
                return None, f"{kind} has a reparametrized weight"
            if getattr(module, "divisor_override", None) is not None and target is nn.AvgPool1d:
                return None, f"{kind} uses divisor_override"
            return target, None
        if base in known or (name is not None and cls.__module__.startswith("torch.nn.")):
            return None, f"{kind} is not known"
        # Lazy layers without a dimension, such as LazyLinear, have no shape yet.
        lazy = nn.parameter.UninitializedParameter
        kernels = [k for k, v in parameters.items() if not isinstance(v, lazy) and v.dim() == source + 2]
        return None, (f"{kind} owns {', '.join(kernels)} with {source + 2} axes" if kernels else None)

    def _build(self, module: nn.Module, cls: type, steps: int, axis: int) -> nn.Module:
        """Create the counterpart of a layer with the same options."""
        accepted = inspect.signature(cls).parameters
        options = {k: v for k, v in vars(module).items() if k in accepted}
        for key, value in options.items():
            if isinstance(value, (tuple, list)):
                pairs = key == "padding" and isinstance(module, _PADDINGS)
                options[key] = _resize_pairs(value, steps, axis) if pairs else _resize(tuple(value), steps, axis)
        if cls is nn.LPPool1d and isinstance(options["kernel_size"], tuple):
            options["kernel_size"] = options["kernel_size"][0]  # it does not accept tuples
        if isinstance(module, nn.Upsample) and module.mode in _LINEAR_MODES.values():
            dimension = next(n for n, mode in _LINEAR_MODES.items() if mode == module.mode)
            options["mode"] = _LINEAR_MODES[dimension + steps]
        if "bias" in accepted and "bias" in module._parameters:
            # Normalization layers without weights have affine=False instead.
            options["bias"] = module.bias is not None or not getattr(module, "affine", True)
        tensors = [*module.parameters(False), *module.buffers(False)]
        if tensors and "device" in accepted:
            options.update(device=tensors[0].device, dtype=tensors[0].dtype)
        return cls(**options).train(module.training)

    def _transfer(self, old: nn.Module, new: nn.Module, policy, steps: int, axis: int, parameters: dict) -> None:
        """Carry over weights, frozen parameters, shared parameters and hooks."""
        for name, parameter in old.named_parameters(recurse=False):
            shared = parameters.get(id(parameter))
            if shared is not None and shared.shape == getattr(new, name).shape:
                setattr(new, name, shared)
                continue
            value = getattr(new, name)
            value.requires_grad_(parameter.requires_grad)
            if policy is not None:
                with torch.no_grad():
                    value.copy_(self._convert_weight(old, name, parameter, value.shape, policy, steps, axis))
            parameters[id(parameter)] = value
        for name, buffer in old.named_buffers(recurse=False):
            if name not in new._buffers:  # added by the user
                new.register_buffer(name, buffer, persistent=name not in old._non_persistent_buffers_set)
            elif policy is not None:
                new._buffers[name].copy_(buffer)
        for name, value in vars(old).items():
            if "_hook" in name and value not in (None, {}):  # False marks backward hooks of the former kind
                for key, hook in value.items() if isinstance(value, dict) else ():
                    if getattr(hook, "with_module", False):  # bound to the old layer
                        value[key] = type(hook)(hook.hook, new)
                setattr(new, name, value)

    @staticmethod
    def _convert_weight(layer, name, weight, shape, policy, steps, axis) -> torch.Tensor:
        if weight.shape == shape and weight.dim() < 3:  # biases and normalization
            return weight
        if callable(policy):
            weight = policy(weight.detach().clone(), tuple(shape))
            if not isinstance(weight, torch.Tensor) or weight.shape != shape:
                got = tuple(weight.shape) if isinstance(weight, torch.Tensor) else type(weight).__name__
                raise ValueError(f"The weight policy returned {got} instead of a tensor of shape {tuple(shape)}.")
            return weight
        transposed = isinstance(layer, nn.modules.conv._ConvTransposeNd)
        strides = layer.stride if hasattr(layer, "stride") else (1,) * (weight.dim() - 2)
        for _ in range(abs(steps)):
            spatial = weight.dim() - 2
            index = axis % (spatial + (steps > 0))
            # Of a transposed convolution, only every stride-th value of the kernel reaches the same output.
            stride = 1
            if steps < 0:
                size = weight.shape[2 + index]
                stride = min(strides[index], size) if transposed else 1
                if policy == "sum":
                    weight = weight.sum(2 + index) / stride
                else:
                    weight = weight.select(2 + index, (size - 1) // 2)
                strides = _resize(strides, -1, axis)
            else:
                strides = _resize(strides, 1, axis)
                size = _resize(tuple(weight.shape[2:]), 1, axis)[index]
                stride = min(strides[index], size) if transposed else 1
                weight = weight.unsqueeze(2 + index)
                if policy == "inflate":
                    weight = weight.expand(*[-1] * (2 + index), size, *[-1] * (spatial - index)) * (stride / size)
                else:
                    start = (size - stride) // 2
                    wide = weight.new_zeros(*weight.shape[: 2 + index], size, *weight.shape[3 + index :])
                    wide.narrow(2 + index, start, stride).copy_(weight.expand_as(wide.narrow(2 + index, start, stride)))
                    weight = wide
        return weight


def _resize(values: tuple, steps: int, axis: int) -> tuple:
    """Remove a spatial value, or repeat the neighbor of a new one."""
    values = list(values)
    for _ in range(abs(steps)):
        if steps < 0:
            del values[axis]
        else:
            index = axis % (len(values) + 1)
            values.insert(index, values[min(index, len(values) - 1)])
    return tuple(values)


def _resize_pairs(values, steps: int, axis: int) -> tuple:
    """Like _resize for the arguments of padding layers, which are pairs that start with the last axis."""
    pairs = [tuple(values[i : i + 2]) for i in range(0, len(values), 2)][::-1]
    return tuple(v for pair in _resize(tuple(pairs), steps, axis)[::-1] for v in pair)
