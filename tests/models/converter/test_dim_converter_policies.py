"""Weight policies, options, shared layers and unsupported layers of DimConverter."""

import re
import warnings

import pytest
import torch
import torch.nn as nn

from zae_engine.models.converter import DimConverter
from zae_engine.models.foundations import resnet18, seresnet18


def convert(model, pattern, **options):
    torch.manual_seed(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return DimConverter(model).convert(pattern, **options)


def periodic(model):
    """Without borders, so that a constant axis stays constant."""
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            module.padding_mode = "circular"
            if module.padding != "same":
                module._reversed_padding_repeated_twice = [p for p in reversed(module.padding) for _ in range(2)]
    return model.double().eval()


def layers(n):
    """One layer of every convertible kind for n dimensions."""

    def get(name):
        return getattr(nn, f"{name}{n}d")

    return nn.Sequential(
        get("ReflectionPad")(1),
        get("Conv")(2, 4, 3, padding="same", bias=False),
        get("BatchNorm")(4, momentum=0.3),
        get("AvgPool")(3, 1, 1),
        get("Conv")(4, 4, 2, 2, groups=2),
        get("InstanceNorm")(4, affine=True),
        get("LPPool")(2, 1),
        get("ConvTranspose")(4, 6, 4, 2, padding=1, groups=2),
        nn.Upsample(scale_factor=2, mode={1: "linear", 2: "bilinear", 3: "trilinear"}[n]),
        get("Dropout")(0.5),
        get("ConstantPad")(1, 0.5),
        get("MaxPool")(2),
        get("AdaptiveAvgPool")(1),
    )


def options(model):
    """The printed options, with one number instead of equal ones for every axis."""
    return re.sub(r"\((\d+),?(?: \1,?)*\)", r"\1", repr(model))


# Structure


@pytest.mark.parametrize("source", [1, 2, 3])
@pytest.mark.parametrize("target", [1, 2, 3])
def test_every_layer_has_the_options_of_the_target(source, target):
    converted, expected = convert(layers(source), f"{source}d -> {target}d", strict=True), layers(target)
    assert options(converted) == options(expected)
    assert {k: v.shape for k, v in converted.state_dict().items()} == {
        k: v.shape for k, v in expected.state_dict().items()
    }
    assert converted(torch.rand(2, 2, *[8] * target)).shape == (2, 6, *[1] * target)


def test_structure_only_is_the_default_and_the_original_is_unchanged():
    model = resnet18()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    converted = convert(model, "2d -> 1d")
    assert not torch.allclose(converted.body[0][0].conv1.weight, model.body[0][0].conv1.weight.sum(-1))
    assert torch.equal(converted.fc.weight, model.fc.weight)  # needs no conversion
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_axis_selects_the_values_of_rectangular_layers():
    model = nn.Sequential(nn.Conv2d(1, 1, (3, 5), (1, 2), (0, 2)), nn.ZeroPad2d((1, 2, 3, 4)))
    last, first = convert(model, "2d -> 1d"), convert(model, "2d -> 1d", axis=0)
    assert (last[0].kernel_size, last[0].stride, last[0].padding, last[1].padding) == ((3,), (1,), (0,), (3, 4))
    assert (first[0].kernel_size, first[0].stride, first[0].padding, first[1].padding) == ((5,), (2,), (2,), (1, 2))
    last, first = convert(model, "2d -> 3d"), convert(model, "2d -> 3d", axis=0)
    assert last[0].kernel_size == (3, 5, 5) and last[1].padding == (1, 2, 1, 2, 3, 4)
    assert first[0].kernel_size == (3, 3, 5) and first[1].padding == (1, 2, 3, 4, 3, 4)


def test_state_of_layers_is_kept():
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2), nn.BatchNorm2d(2, affine=False)).double()
    model[0].weight.requires_grad_(False)
    model[1].eval()
    calls = []
    model[0].register_forward_hook(lambda module, args, output: calls.append(type(module)))
    converted = convert(model, "2d -> 1d")
    assert not converted[0].weight.requires_grad and converted[0].bias.requires_grad
    assert converted[0].training and not converted[1].training
    assert converted(torch.rand(2, 1, 8).double()).dtype == torch.float64 and calls == [nn.Conv1d]


def test_shared_layers_and_weights_stay_shared():
    conv, tied = nn.Conv2d(2, 2, 3, padding=1), nn.Conv2d(2, 2, 3, padding=1)
    tied.weight = conv.weight
    converted = convert(nn.ModuleList([conv, nn.Sequential(conv, tied)]), "2d -> 1d", weights="sum")
    assert converted[0] is converted[1][0] and isinstance(converted[0], nn.Conv1d)
    assert converted[1][1].weight is converted[0].weight and converted[1][1].bias is not converted[0].bias


def test_only_layers_of_the_source_dimension_change():
    model = nn.ModuleList([nn.Conv1d(1, 1, 3), nn.Conv2d(1, 1, 3), nn.Conv3d(1, 1, 3)])
    assert [type(m) for m in convert(model, "2d -> 1d")] == [nn.Conv1d, nn.Conv1d, nn.Conv3d]


def test_a_converter_can_be_reused_and_converts_a_single_layer():
    converter = DimConverter(nn.Conv2d(1, 1, 3))
    assert [type(converter.convert(p)) for p in ("2d -> 1d", "2D->3D", "2d -> 2d")] == [
        nn.Conv1d,
        nn.Conv3d,
        nn.Conv2d,
    ]


def test_lazy_layers_need_their_first_input():
    model = nn.Sequential(nn.LazyConv2d(3, 3), nn.LazyBatchNorm2d())
    with pytest.raises(ValueError, match="Call `forward`"):
        convert(model, "2d -> 1d")
    model(torch.rand(2, 5, 8, 8))
    assert convert(model, "2d -> 1d", weights="sum")(torch.rand(2, 5, 8)).shape == (2, 3, 6)


def test_attention_blocks_keep_the_parameters_of_former_checkpoints():
    assert sum(name.endswith("fc.bias") for name in seresnet18().state_dict()) == 9  # eight blocks and the classifier


# Weights


@pytest.mark.parametrize("axis", [0, 1])
def test_sum_equals_the_original_on_constant_axes(axis):
    model = periodic(resnet18())
    converted = convert(model, "2d -> 1d", weights="sum", axis=axis)
    x = torch.rand(2, 3, 64).double()
    repeated = x.unsqueeze(2 + axis).expand(2, 3, 64, 64)
    assert torch.allclose(converted(x), model(repeated))


@pytest.mark.parametrize("target, axis", [(2, 0), (2, 1), (3, 0), (3, -1)])
@pytest.mark.parametrize("policy", ["inflate", "center"])
def test_expansion_equals_the_original_on_constant_axes(policy, target, axis):
    model = periodic(
        nn.Sequential(
            nn.Conv1d(2, 4, 3, padding=1), nn.BatchNorm1d(4), nn.ReLU(), nn.Conv1d(4, 4, 2, 2), nn.MaxPool1d(2)
        ).append(nn.ConvTranspose1d(4, 4, 2, 2))
    )
    converted = convert(model, f"1d -> {target}d", weights=policy, axis=axis)
    x = torch.rand(2, 2, 16).double()
    y, repeated = model(x), x
    for _ in range(target - 1):
        position = 2 + axis % (repeated.dim() - 1)
        repeated = repeated.unsqueeze(position).expand(*[-1] * position, 16, *[-1] * (repeated.dim() - position))
        y = y.unsqueeze(position).expand(*[-1] * position, 8, *[-1] * (y.dim() - position))
    assert torch.allclose(converted(repeated), y)


@pytest.mark.parametrize("layer", [nn.Conv2d(2, 4, 3), nn.ConvTranspose2d(2, 4, 4, 2), nn.ConvTranspose2d(2, 4, 3, 2)])
@pytest.mark.parametrize("up, down", [("inflate", "sum"), ("center", "center")])
def test_round_trip_restores_the_weights(layer, up, down):
    for axis in (0, -1):
        higher = convert(layer, "2d -> 3d", weights=up, axis=axis)
        restored = convert(higher, "3d -> 2d", weights=down, axis=axis)
        assert torch.allclose(restored.weight, layer.weight) and torch.equal(restored.bias, layer.bias)


def test_custom_policy():
    shapes = []

    def mean(weight, shape):
        shapes.append(shape)
        return weight.mean(-1)

    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2))
    model[1].running_mean += 3
    converted = convert(model, "2d -> 1d", weights=mean)
    assert shapes == [(2, 1, 3)] and torch.equal(converted[0].weight, model[0].weight.mean(-1))
    assert torch.equal(converted[1].running_mean, model[1].running_mean)
    with pytest.raises(ValueError, match="returned \\(2, 1, 3, 3\\)"):
        convert(model, "2d -> 1d", weights=lambda weight, shape: weight)


# Reports


class Custom(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.rand(2, 2, 3, 3))


class Standardized(nn.Conv2d):
    pass


@pytest.mark.parametrize(
    "layer, reason",
    [
        (Custom(), "Custom owns kernel with 4 axes"),
        (Standardized(1, 1, 3), "Standardized is not known"),
        (nn.PixelShuffle(2), "PixelShuffle exists for 2d only"),
        (nn.UpsamplingBilinear2d(4), "UpsamplingBilinear2d is not known"),
        (nn.Upsample(4, mode="bicubic"), "bicubic"),
        (nn.LayerNorm((4, 8, 8)), "LayerNorm over"),
        (nn.AvgPool2d(2, divisor_override=3), "divisor_override"),
        (torch.nn.utils.parametrizations.weight_norm(nn.Conv2d(1, 1, 3)), "ParametrizedConv2d is not known"),
    ],
)
def test_unsupported_layers_are_reported_and_kept(layer, reason):
    converter = DimConverter(nn.ModuleDict({"known": nn.Conv2d(1, 1, 3), "other": layer}))
    with pytest.warns(UserWarning, match=reason):
        converted = converter.convert("2d -> 1d")
    assert list(converter.unsupported) == ["other"]
    assert type(converted["other"]).__name__ == type(layer).__name__ and isinstance(converted["known"], nn.Conv1d)
    with pytest.raises(ValueError, match=reason):
        converter.convert("2d -> 1d", strict=True)


def test_layers_without_dimension_are_not_reported():
    model = nn.Sequential(nn.Conv2d(1, 8, 3), nn.GroupNorm(2, 8), nn.Upsample(scale_factor=2), nn.Linear(4, 4))
    convert(model.extend([nn.LayerNorm(4), nn.Flatten(), nn.ReLU()]), "2d -> 1d", strict=True)


def test_nothing_to_convert_is_reported():
    with pytest.warns(UserWarning, match="found no 3d layer"):
        DimConverter(resnet18()).convert("3d -> 2d")


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"pattern": "2 -> 1"}, "Invalid pattern"),
        ({"pattern": "2d -> 4d"}, "Invalid pattern"),
        ({"pattern": "2d -> 1d", "weights": "inflate"}, "Invalid weights"),
        ({"pattern": "2d -> 3d", "weights": "sum"}, "Invalid weights"),
        ({"pattern": "2d -> 1d", "axis": 2}, "Axis 2"),
        ({"pattern": "3d -> 1d", "axis": -3}, "Axis -3"),
    ],
)
def test_invalid_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        DimConverter(nn.Conv2d(1, 1, 3)).convert(**arguments)


def test_layers_can_be_added():
    class Extended(DimConverter):
        correction_map = {**DimConverter.correction_map, nn.Conv1d: Standardized}

    assert type(Extended(nn.Conv1d(1, 1, 3)).convert("1d -> 2d")) is Standardized


def test_lazy_linear_does_not_prevent_the_conversion():
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.LazyLinear(3))
    assert DimConverter(model).convert("2d -> 1d", strict=True)(torch.rand(2, 1, 8)).shape == (2, 3)


def test_lp_pool_with_one_size_per_axis():
    new = DimConverter(nn.LPPool2d(2, (3, 2))).convert("2d -> 1d")
    x = torch.rand(1, 1, 9)
    assert torch.equal(new(x), nn.LPPool1d(2, 3)(x))


def test_hooks_that_use_the_layer_get_the_new_one():
    layer = nn.Conv2d(1, 1, 3)
    seen = []
    layer.register_load_state_dict_pre_hook(lambda module, *args: seen.append(module))
    new = DimConverter(layer).convert("2d -> 1d")
    new.load_state_dict(new.state_dict())
    assert len(seen) == 1 and seen[0] is new


@pytest.mark.parametrize("weights", [None, "sum"])
def test_additional_buffers_are_kept(weights):
    layer = nn.Conv2d(1, 1, 3)
    layer.register_buffer("mask", torch.ones(1))
    layer.register_buffer("other", torch.zeros(2), persistent=False)
    new = DimConverter(layer).convert("2d -> 1d", weights=weights, strict=True)
    assert type(new) is nn.Conv1d and new.mask.tolist() == [1] and new.other.tolist() == [0, 0]
    assert set(new.state_dict()) == {"weight", "bias", "mask"}


HOOKS = [name for name in dir(nn.Module) if name.startswith("register_") and name.endswith("_hook")]


@pytest.mark.parametrize("hook", HOOKS)
def test_every_kind_of_hook_is_kept(hook):
    calls = []
    layer = nn.Conv2d(1, 1, 3)
    getattr(layer, hook)(lambda *args, **kwargs: calls.append(hook))
    new = DimConverter(nn.Sequential(layer)).convert("2d -> 1d")
    new(torch.rand(1, 1, 5, requires_grad=True)).sum().backward()
    new.load_state_dict(new.state_dict())
    assert calls
