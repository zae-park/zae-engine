"""Stages, blocks and features of AutoEncoder and VAE."""

import copy
import pickle
from functools import partial

import pytest
import torch
import torch.nn as nn

from zae_engine.models import AutoEncoder, VAE
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night.blocks import BasicBlock, Bottleneck, UNetBlock

X = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def build(block=UNetBlock, layers=(1, 1), cls=AutoEncoder, **options):
    torch.manual_seed(0)
    return cls(block, ch_in=3, ch_out=1, width=4, layers=layers, **options)


@pytest.mark.parametrize("skip_connect", [False, True])
@pytest.mark.parametrize("layers", [(1,), (2, 1, 1), (1, 1, 1, 1, 1)])
@pytest.mark.parametrize("block", [BasicBlock, Bottleneck, UNetBlock, partial(Bottleneck)])
def test_any_block_and_number_of_stages(block, layers, skip_connect):
    model = build(block, layers, skip_connect=skip_connect)
    output = model(X)
    assert output.shape == (2, 1, 32, 32)
    output.sum().backward()
    # DDP waits for the gradients of all of these.
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("block", [BasicBlock, Bottleneck, UNetBlock])
def test_skip_features_have_the_resolution_of_the_decoder(block):
    model = build(block, (2, 1, 1), skip_connect=True)
    feature, skips = model.encode(X)
    assert feature.shape[-1] == 4 and [skip.shape[-1] for skip in skips] == [32, 16, 8]
    plain, none = build(block, (2, 1, 1)).encode(X)
    assert none == [] and plain.shape == feature.shape


def test_every_skip_feature_matters():
    model = build(skip_connect=True).eval()
    feature, skips = model.encode(X)
    reference = model.decode(model.bottleneck(feature), skips)
    assert torch.equal(reference, model(X))
    for i in range(len(skips)):
        changed = [skip + (k == i) for k, skip in enumerate(skips)]
        assert not torch.allclose(reference, model.decode(model.bottleneck(feature), changed))


def test_bottleneck_uses_all_options():
    model = AutoEncoder(
        UNetBlock, ch_in=4, ch_out=1, width=4, layers=[1, 1], groups=2, dilation=2, norm_layer=partial(nn.GroupNorm, 2)
    )
    assert isinstance(model.bottleneck.norm1, nn.GroupNorm)
    assert model.bottleneck.conv2.groups == 2 and model.bottleneck.conv2.dilation == (2, 2)


def test_subclass_with_hooks_of_the_former_release():
    class Former(AutoEncoder):
        def forward(self, x):
            self.feature_vectors = []
            self.encoder(x)
            x = self.bottleneck(self.feature_vectors.pop())
            for up_pool, stage in zip(self.up_pools, self.decoder):
                x = stage(torch.cat((up_pool(x), self.feature_vectors.pop()), dim=1))
            return self.sig(self.fc(x))

    former, current = build(cls=Former, skip_connect=True).eval(), build(skip_connect=True).eval()
    assert torch.equal(former(X), current(X))
    assert current.feature_vectors == []
    current.remove_hooks()
    with pytest.raises(RuntimeError, match="remove_hooks"):
        current(X)


class Scaled(UNetBlock):
    def forward(self, x):
        return 0.5 * super().forward(x)


class Independent(torch.nn.Module):
    """Not a subclass, but with the layers that release 0.7.6 required."""

    def __init__(self, ch_in, ch_out, stride=1, groups=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.conv = nn.Conv2d(ch_in, ch_out, 3, padding=1, groups=groups)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(stride, stride)

    def forward(self, x):
        return self.pool(self.relu2(self.conv(x)))


@pytest.mark.parametrize("block", [Scaled, Independent, partial(Scaled)])
def test_custom_unet_blocks_keep_the_architecture_of_the_former_release(block):
    model = build(block, (1, 1, 1, 1), skip_connect=True)
    inputs = [next(m for m in stage.modules() if isinstance(m, nn.Conv2d)).in_channels for stage in model.decoder]
    assert inputs == [64, 32, 16, 8]
    assert model(X).shape == (2, 1, 32, 32)


def test_changes_and_hooks_of_the_encoder_are_used():
    model = build(skip_connect=True).eval()
    calls, reference = [], model(X)
    for module in (model.encoder, model.encoder.body, model.encoder.body[0], model.encoder.body[0][0]):
        module.register_forward_hook(lambda module, args, output: calls.append(type(output)))
    assert torch.equal(model(X), reference) and calls == [torch.Tensor] * 4
    model.encoder.stem = nn.Conv2d(3, 3, 1)
    assert not torch.allclose(model(X), reference)


def test_copies_and_exports():
    model = build(skip_connect=True).eval()
    reference = model(X)
    assert torch.equal(copy.deepcopy(model)(X), reference) and model.feature_vectors == []
    assert torch.equal(pickle.loads(pickle.dumps(model))(X), reference)
    assert torch.allclose(torch.export.export(model, (X,)).module()(X), reference)
    assert torch.allclose(torch.compile(model, backend="eager")(X), reference)
    assert torch.allclose(torch.jit.trace(model, X)(X), reference)


@pytest.mark.parametrize("skip_connect", [False, True])
def test_vae_with_three_stages_and_expansion(skip_connect):
    model = build(Bottleneck, (1, 1, 1), cls=VAE, encoder_output_shape=(64, 4, 4), skip_connect=skip_connect)
    output, mu, logvar = model(X)
    assert output.shape == (2, 1, 32, 32) and mu.shape == logvar.shape == (2, 128)
    model = build(BasicBlock, (1, 1, 2, 1), cls=VAE, encoder_output_shape=[32, 2, 2], skip_connect=skip_connect)
    assert model(X)[0].shape == (2, 1, 32, 32)


@pytest.mark.parametrize("block", [BasicBlock, UNetBlock])
def test_conversion_to_one_dimension(block):
    model = DimConverter(build(block, (1, 1, 1), skip_connect=True)).convert("2d -> 1d")
    assert model(X[..., 0]).shape == (2, 1, 32)
