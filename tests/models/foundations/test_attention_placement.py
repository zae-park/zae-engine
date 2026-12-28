"""Placement and reduction of attention modules in ResNets."""

import pytest
import torch
import torchvision
from torchvision.ops import SqueezeExcitation

from zae_engine.models import CNNBase
from zae_engine.models.foundations import cbamresnet18, cbamresnet50, resnet, resnet18, seresnet18, seresnet50
from zae_engine.nn_night.blocks import BasicBlock, Bottleneck, UNetBlock


@pytest.mark.parametrize("n, last", [(18, "bn2"), (50, "bn3")])
def test_se_resnet_of_the_paper_matches_torchvision_parts(n, last):
    torch.manual_seed(0)
    reference = getattr(torchvision.models, f"resnet{n}")()
    model = getattr(resnet, f"resnet{n}")()
    mapper = getattr(resnet, "__weight_mapper")
    model.load_state_dict(mapper(reference.state_dict(), model.state_dict()))
    resnet.se_injection(model, reduction=16, placement="residual")

    stages = (reference.layer1, reference.layer2, reference.layer3, reference.layer4)
    for stage, stage_ in zip(stages, model.body):
        for block, block_ in zip(stage, stage_):
            channels = getattr(block, last).num_features
            attention = SqueezeExcitation(channels, channels // 16)
            block_.attention.load_state_dict(
                dict(zip(block_.attention.state_dict(), attention.state_dict().values())), strict=True
            )
            setattr(block, last, torch.nn.Sequential(getattr(block, last), attention))
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(x), reference.eval()(x), atol=1e-4, rtol=1e-4)


def test_se_resnet50_has_the_published_size():
    with torch.device("meta"):
        base = sum(p.numel() for p in resnet.resnet50().parameters())
        added = sum(p.numel() for p in seresnet50(reduction=16, placement="residual").parameters()) - base
    assert added == 28_088_024 - 25_557_032


@pytest.mark.parametrize("create", [seresnet18, cbamresnet18])
def test_defaults_keep_checkpoints_valid(create):
    names = create().state_dict()
    assert "body.0.0.0.conv1.weight" in names
    assert any(name.startswith("body.0.0.1.") for name in names)
    assert not any("attention" in name for name in names)
    assert not any("attention" in name for name in resnet18().state_dict())


@pytest.mark.parametrize("block", [BasicBlock, Bottleneck])
@pytest.mark.parametrize("inject", [resnet.se_injection, resnet.cbam_injection])
def test_attention_is_applied_before_the_shortcut(block, inject):
    model = inject(CNNBase(block, 3, 4, 16, [2, 1]), reduction=4, placement="residual").eval()
    layer = model.body[0][1]
    seen = []
    layer.attention.register_forward_hook(lambda module, args, output: seen.append(output.clone()))
    x = torch.rand(1, layer.ch_in, 8, 8)
    out = layer(x)
    torch.testing.assert_close(out, (seen[0] + x).relu())
    model(torch.rand(2, 3, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_reduction_sets_the_inner_channels():
    assert seresnet18(reduction=16).body[0][0][1].fc.out_channels == 4
    assert cbamresnet18(reduction=4, placement="residual").body[0][0].attention.se_module.fc.out_channels == 16


def test_wrong_placement():
    with pytest.raises(ValueError, match="placement"):
        seresnet18(placement="inside")
    with pytest.raises(ValueError, match="shortcut"):
        resnet.se_injection(CNNBase(UNetBlock, 3, 4, 16, [1]), placement="residual")


def test_cbam_resnet50_of_the_authors():
    with torch.device("meta"):
        base = sum(p.numel() for p in resnet.resnet50().parameters())
        model = cbamresnet50(reduction=16, placement="residual", max_pool=True, spatial_norm=True)
        se = sum(p.numel() for p in seresnet50(reduction=16, placement="residual").parameters())
    # Channel attention has the size of SE. Each block adds a 7x7 convolution of two maps and a normalization.
    assert sum(p.numel() for p in model.parameters()) - base == (se - base) + 16 * (2 * 7 * 7 + 2)


def test_cbam_options_are_converted_to_2d():
    model = cbamresnet18(placement="residual", max_pool=True, spatial_norm=True)
    attention = model.body[0][0].attention
    assert isinstance(attention.se_module.max_pool, torch.nn.AdaptiveMaxPool2d)
    assert isinstance(attention.norm, torch.nn.BatchNorm2d) and attention.norm.momentum == 0.01
    model(torch.rand(2, 3, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
