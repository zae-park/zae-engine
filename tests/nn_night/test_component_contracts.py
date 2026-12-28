"""Shapes, devices and side effects of blocks and layers."""

import pytest
import torch
import torch.nn as nn

from zae_engine.nn_night import layers
from zae_engine.nn_night.blocks import CBAM1d, SE1d
from zae_engine.nn_night.blocks.conv_block import ConvBlock

ENCODINGS = [
    layers.SinusoidalPositionalEncoding,
    layers.LearnablePositionalEncoding,
    layers.RotaryPositionalEncoding,
    layers.RelativePositionalEncoding,
    layers.AdaptivePositionalEncoding,
]


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_position_encodings_follow_the_device_and_type(encoding):
    # The meta device stands in for CUDA: mixing it with the CPU is an error too.
    assert encoding(8).to("meta")(torch.rand(2, 5, 8, device="meta")).device.type == "meta"
    assert encoding(8).to(torch.float16)(torch.rand(2, 5, 8, dtype=torch.float16)).dtype == torch.float16


def test_sinusoidal_encoding_is_the_one_of_the_paper():
    result = layers.SinusoidalPositionalEncoding(8)(torch.zeros(1, 5, 8))[0]
    for position in range(5):
        for i in range(4):
            angle = torch.tensor(position / 10000 ** (2 * i / 8))
            assert torch.allclose(result[position, 2 * i : 2 * i + 2], torch.stack((angle.sin(), angle.cos())))


def test_buffers_of_encodings_are_not_saved():
    assert layers.RotaryPositionalEncoding(8).state_dict() == {}


@pytest.mark.parametrize("kernel_size", [3, 5, (3, 7)])
@pytest.mark.parametrize("dilate", [1, 2])
@pytest.mark.parametrize("pre_norm", [False, True])
def test_conv_block_uses_its_options(kernel_size, dilate, pre_norm):
    block = ConvBlock(3, 4, kernel_size=kernel_size, dilate=dilate, pre_norm=pre_norm)
    assert block.conv.kernel_size == (kernel_size if isinstance(kernel_size, tuple) else (kernel_size,) * 2)
    assert block(torch.rand(2, 3, 16, 16)).shape == (2, 4, 16, 16)


def test_conv_block_in_one_dimension():
    block = ConvBlock(3, 4, 5, conv_layer=nn.Conv1d, norm_layer=nn.BatchNorm1d)
    assert block(torch.rand(2, 3, 16)).shape == (2, 4, 16)


@pytest.mark.parametrize("block", [SE1d, CBAM1d])
def test_attention_does_not_change_its_input(block):
    x = torch.rand(2, 8, 16)
    before = x.clone()
    block(8)(x)
    assert torch.equal(x, before)
