"""Axes, masks and devices of the Transformer builders."""

import pytest
import torch
import torch.nn as nn

from zae_engine.models import BertBase, DecoderBase, EncoderBase, TransformerBase
from zae_engine.models.foundations import TimeSeriesBert

IDS = torch.randint(0, 9, (4, 7), generator=torch.Generator().manual_seed(0))


def coder(cls=EncoderBase, **options):
    torch.manual_seed(0)
    return cls(16, 2, num_heads=2, dim_feedforward=32, **options).eval()


def test_samples_of_a_batch_are_independent():
    x = torch.rand(4, 7, 16)
    encoder, decoder = coder(), coder(DecoderBase)
    assert torch.allclose(encoder(x)[:1], encoder(x[:1]), atol=1e-6)
    assert torch.allclose(decoder(x, x + 1)[:1], decoder(x[:1], x[:1] + 1), atol=1e-6)
    model = TimeSeriesBert(9, 16, 7, 1, 2, 32).eval()
    assert torch.allclose(model(IDS)[:1], model(IDS[:1]), atol=1e-6)


def test_padding_does_not_change_other_positions():
    x, padding = torch.rand(4, 7, 16), torch.zeros(4, 7, dtype=torch.bool)
    padding[:, 5:] = True
    changed = x.masked_fill(padding[..., None], 9.0)
    encoder = coder()
    first, second = encoder(x, src_key_padding_mask=padding), encoder(changed, src_key_padding_mask=padding)
    assert torch.allclose(first[:, :5], second[:, :5], atol=1e-6)


def test_sequence_first_is_still_available():
    x = torch.rand(7, 4, 16)
    assert torch.allclose(coder(batch_first=False)(x), coder()(x.transpose(0, 1)).transpose(0, 1), atol=1e-6)


def test_layer_factory_without_batch_first():
    class Layer(nn.Linear):
        def __init__(self, d_model, nhead, dim_feedforward, dropout):
            super().__init__(d_model, d_model)

    assert len(coder(layer_factory=Layer).layers) == 2


def test_encoder_mask_is_not_used_for_the_memory():
    model = TransformerBase(nn.Embedding(9, 16), encoder=coder(), decoder=coder(DecoderBase)).eval()
    causal = nn.Transformer.generate_square_subsequent_mask(7)
    plain = model(IDS, IDS[:, :5], src_mask=causal)
    assert plain.shape == (4, 5, 16)
    assert not torch.allclose(plain, model(IDS, IDS[:, :5], src_mask=causal, memory_mask=causal[:5]))


def test_default_encoder_returns_the_embeddings():
    embedding = nn.Embedding(9, 16)
    assert torch.equal(TransformerBase(embedding)(IDS), embedding(IDS))


def test_bert_creates_its_ids_on_the_device_of_the_input():
    class Embedding(nn.Module):
        def forward(self, *ids):
            assert {i.device for i in ids} == {ids[0].device}
            return torch.rand(*ids[0].shape, 16)

    BertBase(Embedding(), coder())(IDS)
    if torch.cuda.is_available():
        BertBase(Embedding(), coder())(IDS.cuda())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_timeseries_bert_on_cuda():
    assert TimeSeriesBert(9, 16, 7, 1, 2, 32).cuda()(IDS.cuda()).device.type == "cuda"
