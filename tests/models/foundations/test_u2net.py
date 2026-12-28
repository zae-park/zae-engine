"""U²-Net against an implementation of the published layer tables, without a download."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from zae_engine.models import NestedUNet
from zae_engine.models.foundations import u2net


def conv(ch_in, ch_out, rate=1):
    return nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, padding=rate, dilation=rate), nn.BatchNorm2d(ch_out), nn.ReLU())


def resize(x, target):
    return F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)


class PooledRSU(nn.Module):
    """RSU7, RSU6, RSU5 and RSU4: every layer but the last two is followed by pooling."""

    def __init__(self, height, ch_in, ch_mid, ch_out):
        super().__init__()
        self.stem = conv(ch_in, ch_out)
        self.down = nn.ModuleList(conv(ch_mid if i else ch_out, ch_mid) for i in range(height - 1))
        self.bottom = conv(ch_mid, ch_mid, 2)
        self.up = nn.ModuleList(conv(2 * ch_mid, ch_mid) for _ in range(height - 2)).append(conv(2 * ch_mid, ch_out))

    def forward(self, x):
        stem = x = self.stem(x)
        skips = []
        for layer in self.down[:-1]:
            skips.append(layer(x))
            x = F.max_pool2d(skips[-1], 2, ceil_mode=True)
        last = self.down[-1](x)
        x = self.up[0](torch.cat((self.bottom(last), last), 1))
        for layer in self.up[1:]:
            skip = skips.pop()
            x = layer(torch.cat((resize(x, skip), skip), 1))
        return x + stem


class DilatedRSU(nn.Module):
    """RSU4F: no pooling, but dilation rates 1, 2, 4 and 8."""

    def __init__(self, ch_in, ch_mid, ch_out):
        super().__init__()
        self.stem = conv(ch_in, ch_out)
        self.down = nn.ModuleList([conv(ch_out, ch_mid), conv(ch_mid, ch_mid, 2), conv(ch_mid, ch_mid, 4)])
        self.bottom = conv(ch_mid, ch_mid, 8)
        self.up = nn.ModuleList([conv(2 * ch_mid, ch_mid, 4), conv(2 * ch_mid, ch_mid, 2), conv(2 * ch_mid, ch_out)])

    def forward(self, x):
        stem = self.stem(x)
        a = self.down[0](stem)
        b = self.down[1](a)
        c = self.down[2](b)
        x = self.up[0](torch.cat((self.bottom(c), c), 1))
        x = self.up[1](torch.cat((x, b), 1))
        return self.up[2](torch.cat((x, a), 1)) + stem


class ReferenceU2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(
            [
                PooledRSU(7, 3, 32, 64),
                PooledRSU(6, 64, 32, 128),
                PooledRSU(5, 128, 64, 256),
                PooledRSU(4, 256, 128, 512),
                DilatedRSU(512, 256, 512),
                DilatedRSU(512, 256, 512),
            ]
        )
        self.decoder = nn.ModuleList(
            [
                DilatedRSU(1024, 256, 512),
                PooledRSU(4, 1024, 128, 256),
                PooledRSU(5, 512, 64, 128),
                PooledRSU(6, 256, 32, 64),
                PooledRSU(7, 128, 16, 64),
            ]
        )
        self.fuse = nn.Conv2d(6, 1, 1)
        self.sides = nn.ModuleList(nn.Conv2d(ch, 1, 3, padding=1) for ch in (512, 512, 256, 128, 64, 64))

    def forward(self, x):
        skips = []
        for i, stage in enumerate(self.encoder):
            x = stage(F.max_pool2d(x, 2, ceil_mode=True) if i else x)
            skips.append(x)
        outputs = [self.sides[0](skips.pop())]
        for stage, side in zip(self.decoder, self.sides[1:]):
            skip = skips.pop()
            x = stage(torch.cat((resize(x, skip), skip), 1))
            outputs.append(side(x))
        outputs = [resize(output, outputs[-1]) for output in outputs[::-1]]
        return self.fuse(torch.cat(outputs, 1)), *outputs


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    reference, model = ReferenceU2Net().eval(), u2net().eval()
    source, target = reference.state_dict(), model.state_dict()
    assert len(source) == len(target)
    # Both create their layers in the order of the paper.
    model.load_state_dict(dict(zip(target, source.values())))
    return reference, model


def test_u2net_has_the_published_size():
    with torch.device("meta"):
        assert sum(p.numel() for p in u2net().parameters()) == 44_009_869


@pytest.mark.parametrize("size", [(64, 64), (33, 50)])
def test_u2net_matches_the_reference(models, size):
    x = torch.rand(1, 3, *size)
    with torch.no_grad():
        expected, result = (model(x) for model in models)
    assert len(result) == 7
    for a, b in zip(expected, result):
        assert b.shape == (1, 1, *size)
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-4)


def test_all_parameters_of_u2net_are_trained():
    model = u2net(1, 2)
    outputs = model(torch.rand(2, 1, 32, 32))
    sum(F.binary_cross_entropy_with_logits(o, torch.ones_like(o)) for o in outputs).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_default_nested_unet_keeps_its_parameters():
    with torch.device("meta"):
        model = NestedUNet()
        assert sum(p.numel() for p in model.parameters()) == 65_310_918
    names = list(model.state_dict())
    assert names[:2] == ["encoder.0.stem.weight", "encoder.0.stem.bias"]
    assert names.index("out_conv.weight") < names.index("side_layers.0.weight")
    assert model.decoder_channels[0] == (1024 * 2, 256, 512)


def test_channels_of_each_layer():
    model = NestedUNet(
        width=(4, 4, 6),
        heights=(4, 3, 3),
        dilation_heights=(4, 3, 1),
        middle_width=2,
        encoder_width=(6, 8, 10),
        original=True,
    )
    assert model.decoder_channels == [(20, 2, 6), (14, 2, 4), (10, 2, 4)]
    assert [output.shape for output in model.eval()(torch.rand(1, 3, 21, 17))] == [(1, 1, 21, 17)] * 5
