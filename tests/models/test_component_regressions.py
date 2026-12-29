"""Combinations of blocks, layers and builders that failed in 0.8.0 or gave wrong results."""

import copy
import warnings
from functools import partial

import pytest
import torch
import torch.nn as nn

from zae_engine.models import CNNBase, EncoderBase
from zae_engine.models.builds import nested_autoencoder
from zae_engine.nn_night.blocks import BasicBlock, Bottleneck, CBAM1d, SE1d, UNetBlock
from zae_engine.nn_night.blocks.unet_block import RSUBlock
from zae_engine.nn_night.layers import RotaryPositionalEncoding, SinusoidalPositionalEncoding


@pytest.mark.parametrize("block", [BasicBlock, Bottleneck])
@pytest.mark.parametrize("activation", [nn.ReLU, nn.Sigmoid])
def test_attention_may_end_with_an_activation(block, activation):
    layer = block(8, 8 // block.expansion)
    layer.attention = activation()
    layer(torch.rand(2, 8, 4, 4)).sum().backward()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rotary_positions_in_reduced_precision(dtype):
    layer, x = RotaryPositionalEncoding(16), torch.ones(1, 3000, 16)
    expected = layer(x)
    assert torch.allclose(copy.deepcopy(layer).to(dtype)(x.to(dtype)).float(), expected, atol=0.02)
    assert not layer.state_dict()
    with torch.autocast("cpu", dtype):
        assert torch.equal(layer(x), expected)


@pytest.mark.parametrize("layer", [RotaryPositionalEncoding, SinusoidalPositionalEncoding])
def test_positions_of_integers_and_doubles(layer):
    x = torch.arange(24).reshape(1, 3, 8)
    assert torch.equal(layer(8)(x), layer(8)(x.float()))
    assert layer(8)(x.double()).dtype == torch.float64


def test_rotary_positions_are_exact_in_double_precision():
    angles = torch.arange(20000).double()[:, None] / 10000 ** (torch.arange(0, 16, 2).double() / 16)
    expected = torch.cat([angles.cos() - angles.sin(), angles.sin() + angles.cos()], -1)
    assert torch.allclose(RotaryPositionalEncoding(16)(torch.ones(1, 20000, 16).double())[0], expected, atol=1e-9)


def test_attention_must_keep_the_shape():
    layer = BasicBlock(8, 8)
    layer.attention = nn.AdaptiveAvgPool2d(1)
    with pytest.raises(RuntimeError, match="shape"):
        layer(torch.rand(2, 8, 4, 4))


def test_output_shape_without_a_classifier():
    model = CNNBase(BasicBlock, 3, 5, 8, [1, 1])
    model.fc = nn.Identity()
    assert model.double().get_output_shape((2, 3, 32, 32)) == (2, 16)


def test_zero_initializer_keeps_blocks_without_shortcut():
    model = CNNBase(UNetBlock, 3, 5, 8, [1, 1])
    model.zero_initializer()
    assert all(m.norm2.weight.eq(1).all() for m in model.modules() if isinstance(m, UNetBlock))
    model = CNNBase(BasicBlock, 3, 5, 8, [1, 1])
    model.zero_initializer()
    assert all(m.norm2.weight.eq(0).all() for m in model.modules() if isinstance(m, BasicBlock))


@pytest.mark.parametrize("block", [SE1d, CBAM1d])
def test_unknown_options_are_reported(block):
    with pytest.warns(UserWarning, match="unknown arguments: maxpool") as record:
        block(16, maxpool=True)
    assert record[0].filename == __file__
    with pytest.raises(AssertionError, match=r"reduction \(5\).*ch_in \(16\)"):
        block(16, reduction=5)


class Hidden(nn.TransformerEncoderLayer):
    keywords = ["not those of functools.partial"]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Transposing(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead)


def batch_first_of(factory, **kwargs):
    return EncoderBase(16, 1, layer_factory=factory, num_heads=2, **kwargs).layers[0].self_attn.batch_first


def test_batch_first_of_layer_factories():
    layer = nn.TransformerEncoderLayer
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert batch_first_of(layer) and batch_first_of(partial(layer, activation="gelu"))
        assert not batch_first_of(partial(layer, batch_first=False))
        assert not batch_first_of(Transposing)  # it has its own forward method
        assert batch_first_of(Hidden, batch_first=True) and not batch_first_of(Hidden, batch_first=False)
    with pytest.warns(UserWarning, match="batch_first=True"):
        batch_first_of(Hidden)


@pytest.mark.parametrize(
    "create, name, shape",
    [
        (lambda: BasicBlock(4, 4), "attention", (4, 8, 8)),
        (lambda: Bottleneck(16, 4), "attention", (16, 8, 8)),
        (lambda: SE1d(16), "max_pool", (16, 8)),
        (lambda: CBAM1d(16), "norm", (16, 8)),
        (lambda: RSUBlock(4, 4, 4, height=3, dilation_height=3), "original", (4, 16, 16)),
        (
            lambda: nested_autoencoder.NestedUNet(3, 8, heights=[4, 4], dilation_heights=[2, 2], middle_width=[4, 4]),
            "original",
            (3, 32, 32),
        ),
    ],
)
def test_objects_that_were_pickled_by_0_8_0(create, name, shape):
    model, x = create().eval(), torch.rand(2, *shape)
    state = copy.copy(model.__dict__)
    del state[name]  # did not exist
    old = type(model).__new__(type(model))
    old.__setstate__(state)
    results = zip(*(out if isinstance(out, tuple) else (out,) for out in (old(x), model(x))))
    assert all(torch.equal(result, expected) for result, expected in results)


def test_new_attributes_survive_a_copy():
    block = BasicBlock(4, 4)
    block.attention = nn.Sigmoid()
    assert isinstance(copy.deepcopy(block).attention, nn.Sigmoid)
    assert copy.deepcopy(CBAM1d(16, max_pool=True, spatial_norm=True)).norm is not None
