"""Attention kernels of the transformer models: same results as the layers of PyTorch, and the choice of the kernel."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from zae_engine.models import DecoderBase, EncoderBase, TransformerBase

BATCH, LENGTH, WIDTH, HEADS = 3, 10, 32, 4
TOLERANCE = dict(atol=1e-5, rtol=1e-5)
CAUSAL = nn.Transformer.generate_square_subsequent_mask(LENGTH)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def x():
    return torch.randn(BATCH, LENGTH, WIDTH)


@pytest.fixture
def padding():
    mask = torch.zeros(BATCH, LENGTH, dtype=torch.bool)
    mask[1, 6:] = True
    return mask


@pytest.fixture
def calls(monkeypatch):
    """The mask and the causal hint of each call of scaled_dot_product_attention from Python."""
    seen, original = [], F.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        seen.append((attn_mask is not None, is_causal))
        return original(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    return seen


def encoder(**kwargs):
    return EncoderBase(WIDTH, 2, dim_feedforward=64, num_heads=HEADS, **kwargs).eval()


def decoder(**kwargs):
    return DecoderBase(WIDTH, 2, dim_feedforward=64, num_heads=HEADS, **kwargs).eval()


def plain(model, x, *args, **kwargs):
    """The layers called one after another, as PyTorch runs them."""
    for layer in model.layers:
        x = layer(x, *args, **kwargs)
    return x


@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("kind", ["float", "bool", "heads", "padding", "both"])
def test_masked_inference_matches_pytorch(x, padding, calls, kind, norm_first):
    masks = {
        "float": dict(src_mask=CAUSAL),
        "bool": dict(src_mask=CAUSAL.isinf()),
        "heads": dict(src_mask=CAUSAL.isinf().expand(BATCH * HEADS, -1, -1)),
        "padding": dict(src_key_padding_mask=padding),
        "both": dict(src_mask=CAUSAL.isinf(), src_key_padding_mask=padding),
    }[kind]
    model = encoder(norm_first=norm_first)
    with torch.no_grad():
        expected = plain(model, x, **masks)
        assert not calls  # The path of PyTorch that this package avoids.
        torch.testing.assert_close(model(x, **masks), expected, **TOLERANCE)
    assert calls == [(True, False)] * 2


def test_inference_without_mask_keeps_the_path_of_pytorch(x, calls):
    model = encoder()
    with torch.no_grad():
        assert torch.equal(model(x), plain(model, x))
    assert not calls


def test_sample_of_padding_only_is_finite(x, padding):
    padding[2] = True
    with torch.no_grad():
        assert encoder()(x, src_key_padding_mask=padding).isfinite().all()


@pytest.mark.parametrize("training", [False, True])
def test_causal_encoder(x, calls, training):
    model = encoder(dropout=0.0).train(training)
    expected = plain(model, x, src_mask=CAUSAL)
    calls.clear()
    out = model(x, is_causal=True)
    torch.testing.assert_close(out, expected, **TOLERANCE)
    assert calls == [(False, True)] * 2  # Flash attention needs a call without a mask.
    changed = x.clone()
    changed[:, 5:] += 1
    torch.testing.assert_close(model(changed, is_causal=True)[:, :5], out[:, :5], **TOLERANCE)


@pytest.mark.parametrize("training", [False, True])
def test_causal_decoder(x, calls, training):
    memory, model = torch.randn(BATCH, 7, WIDTH), decoder(dropout=0.0).train(training)
    expected = plain(model, x, memory, tgt_mask=CAUSAL)
    calls.clear()
    torch.testing.assert_close(model(x, memory, tgt_is_causal=True), expected, **TOLERANCE)
    assert calls == [(False, True), (False, False)] * 2


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "mask_kind, padding_kind",
    # PyTorch itself warns about a bool and a float mask in one call.
    [("none", "none"), ("none", "bool"), ("none", "float"), ("bool", "none"), ("float", "none")]
    + [("bool", "bool"), ("float", "float")],
)
def test_causal_is_combined_with_other_masks(x, padding, mask_kind, padding_kind):
    hidden = torch.zeros(LENGTH, LENGTH, dtype=torch.bool)
    hidden[4:, 1] = True

    def convert(mask, kind):
        return {"none": None, "bool": mask, "float": torch.zeros(mask.shape).masked_fill(mask, float("-inf"))}[kind]

    model = encoder(dropout=0.0)
    padding = convert(padding, padding_kind)
    combined = CAUSAL.isinf() | hidden if mask_kind != "none" else CAUSAL.isinf()
    combined = convert(combined, "float" if "float" in (mask_kind, padding_kind) else "bool")
    expected = plain(model, x, src_mask=combined, src_key_padding_mask=padding)
    out = model(x, convert(hidden, mask_kind), padding, is_causal=True)
    torch.testing.assert_close(out, expected, **TOLERANCE)


def test_causal_with_sequence_first_and_unbatched(x):
    model = encoder(batch_first=False)
    first = x.transpose(0, 1)
    with torch.no_grad():
        torch.testing.assert_close(model(first, is_causal=True), plain(model, first, src_mask=CAUSAL), **TOLERANCE)
        model = encoder()
        torch.testing.assert_close(model(x[0], is_causal=True), model(x, is_causal=True)[0], **TOLERANCE)


def test_transformer_passes_the_hints():
    model = TransformerBase(nn.Embedding(20, WIDTH), encoder=encoder(), decoder=decoder()).eval()
    src, tgt = torch.randint(0, 20, (BATCH, LENGTH)), torch.randint(0, 20, (BATCH, LENGTH))
    expected = model(src, tgt, src_mask=CAUSAL, tgt_mask=CAUSAL)
    torch.testing.assert_close(model(src, tgt, src_is_causal=True, tgt_is_causal=True), expected, **TOLERANCE)


def test_other_layers_get_only_the_mask(x):
    class Layer(nn.Module):
        def __init__(self, d_model, nhead, dim_feedforward, dropout):
            super().__init__()

        def forward(self, src, src_mask=None, src_key_padding_mask=None):
            assert torch.backends.mha.get_fastpath_enabled()
            return src + src_mask.sum()

    out = encoder(layer_factory=Layer)(x, is_causal=True)
    torch.testing.assert_close(out, x + LENGTH * (LENGTH - 1), **TOLERANCE)


@pytest.mark.parametrize("enabled", [True, False])
def test_setting_of_pytorch_is_restored(x, padding, enabled):
    before = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(enabled)
    try:
        model = encoder()
        with torch.no_grad(), ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: model(x, src_key_padding_mask=padding), range(40)))
        assert torch.backends.mha.get_fastpath_enabled() is enabled
        with pytest.raises((RuntimeError, AssertionError)):
            model(x, src_key_padding_mask=padding[:, :3])
        assert torch.backends.mha.get_fastpath_enabled() is enabled
    finally:
        torch.backends.mha.set_fastpath_enabled(before)


@pytest.mark.parametrize("masks", [{}, {"is_causal": True}, {"src_mask": CAUSAL}])
def test_compiled_without_graph_breaks(x, masks):
    model = encoder()
    compiled = torch.compile(deepcopy(model), backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x, **masks), model(x, **masks), **TOLERANCE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("training", [False, True])
def test_causal_uses_fused_attention_on_cuda(x, training):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model = encoder(dropout=0.0).cuda().train(training)
    expected = plain(model, x.cuda(), src_mask=CAUSAL.cuda())
    # Fails if neither kernel supports the call. Flash attention needs a GPU of the Ampere generation or newer.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        torch.testing.assert_close(model(x.cuda(), is_causal=True), expected, atol=1e-4, rtol=1e-4)


def test_layers_and_weights_did_not_change():
    layers = nn.ModuleList([nn.TransformerEncoderLayer(WIDTH, HEADS, 64) for _ in range(2)])
    model = encoder()
    model.layers.load_state_dict(layers.state_dict(), strict=True)
    layers.load_state_dict(model.layers.state_dict(), strict=True)
