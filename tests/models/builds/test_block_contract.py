"""Options of CNNBase and the contract for blocks written by users."""

from functools import partial

import pytest
import torch
import torch.nn as nn

from zae_engine.models import VAE, AutoEncoder
from zae_engine.models.builds import CNNBase
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night.blocks import BasicBlock, Bottleneck, UNetBlock

BLOCKS = [BasicBlock, Bottleneck, UNetBlock]


class Minimal(nn.Module):
    """A block without expansion and dilation."""

    def __init__(self, ch_in, ch_out, stride=1, groups=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.conv = nn.Conv2d(ch_in, ch_out, 3, stride, 1, groups=groups)
        self.norm = norm_layer(ch_out)

    def forward(self, x):
        return self.norm(self.conv(x)).relu()


def build(block, layers=(1, 2), **options):
    torch.manual_seed(0)
    return CNNBase(block, ch_in=2, ch_out=5, width=8, layers=layers, **options).eval()


def receptive_field(module, channels):
    """Width of the input area that one output position depends on."""
    x = torch.zeros(1, channels, 41, 41, requires_grad=True)
    module(x)[0, :, 20, 20].sum().backward()
    columns = x.grad.abs().sum((0, 1, 2)).nonzero()
    return int(columns.max() - columns.min()) + 1


def smooth(module):
    """Replace what could hide a dependency."""
    for name, child in module.named_children():
        if isinstance(child, (nn.ReLU, nn.BatchNorm2d)):
            setattr(module, name, nn.Identity())
        smooth(child)
    return module


@pytest.mark.parametrize("dilation", [1, 2, 3])
@pytest.mark.parametrize("block, convolutions", [(BasicBlock, 2), (Bottleneck, 1), (UNetBlock, 2)])
def test_dilation_widens_the_receptive_field(block, convolutions, dilation):
    module = smooth(block(4, 4, dilation=dilation))
    assert receptive_field(module, 4) == 1 + 2 * dilation * convolutions


@pytest.mark.parametrize("block", BLOCKS)
def test_dilation_changes_outputs_but_not_shapes(block):
    x = torch.rand(2, 2, 64, 64)
    plain, dilated = build(block), build(block, dilation=2)
    dilated.load_state_dict(plain.state_dict())
    assert plain.body(plain.stem(x)).shape == dilated.body(dilated.stem(x)).shape
    assert not torch.allclose(plain(x), dilated(x))
    for stage in dilated.body:
        assert all(m.dilation == (2, 2) for m in stage.modules() if isinstance(m, nn.Conv2d) and m.kernel_size[0] == 3)


@pytest.mark.parametrize("skip_connect", [False, True])
def test_dilation_reaches_every_part_of_the_autoencoder(skip_connect):
    model = AutoEncoder(UNetBlock, 2, 1, 4, [1, 1, 1, 1], dilation=2, skip_connect=skip_connect).eval()
    blocks = [m for m in model.modules() if isinstance(m, UNetBlock)]
    assert len(blocks) == 9 and all(b.conv1.dilation == b.conv2.dilation == (2, 2) for b in blocks)
    assert model(torch.rand(1, 2, 32, 32)).shape == (1, 1, 32, 32)


def test_dilation_survives_dimension_conversion():
    model = DimConverter(build(BasicBlock, dilation=2)).convert("2d -> 1d").eval()
    assert model.body[0][0].conv1.dilation == (2,)
    assert model(torch.rand(2, 2, 64)).shape == (2, 5)


def test_minimal_block():
    assert build(Minimal)(torch.rand(2, 2, 64, 64)).shape == (2, 5)
    with pytest.raises(TypeError, match="dilation"):
        build(Minimal, dilation=2)


@pytest.mark.parametrize("block", BLOCKS)
def test_partial_block(block):
    x = torch.rand(2, 2, 64, 64)
    assert torch.equal(build(partial(partial(block)))(x), build(block)(x))


def test_normalization_without_weights():
    model = build(BasicBlock, norm_layer=partial(nn.BatchNorm2d, affine=False))
    assert model(torch.rand(2, 2, 64, 64)).shape == (2, 5)


def test_blocks_of_different_expansion_in_one_stage():
    body = build(BasicBlock).make_body([Bottleneck, BasicBlock, Bottleneck], 8, 8, stride=2).eval()
    assert body(torch.rand(2, 8, 16, 16)).shape == (2, 32, 8, 8)


def test_output_shape_does_not_change_the_model():
    model = CNNBase(BasicBlock, 3, 4, 8, [1, 1])
    model.body[0].eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert model.get_output_shape((2, 3, 32, 32)) == (2, 4)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert model.training and not model.body[0].training and model.body[1].training


@pytest.mark.parametrize("cls, options", [(AutoEncoder, {}), (VAE, {"encoder_output_shape": (16, 4, 4)})])
def test_activation_of_the_output(cls, options):
    def run(**act):
        torch.manual_seed(0)
        model = cls(UNetBlock, 3, 2, 8, [1, 1], **options, **act).eval()
        result = model(torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(0)))
        return result if isinstance(result, torch.Tensor) else result[0]

    raw = run(act_layer=nn.Identity)
    torch.testing.assert_close(run(), raw.sigmoid())
    torch.testing.assert_close(run(act_layer=partial(nn.Softmax, dim=1)), raw.softmax(1))
