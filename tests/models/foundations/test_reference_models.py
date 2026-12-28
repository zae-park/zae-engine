"""Foundations against independent implementations with random weights, without a download."""

import importlib
from collections import OrderedDict
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zae_engine.models.foundations import resnet, unet


class ReferenceUNet(nn.Module):
    """The model of github.com/mateuszbuda/brain-segmentation-pytorch, whose weights unet_brain loads."""

    def __init__(self, width=32):
        super().__init__()

        def block(ch_in, ch_out, name):
            layers = OrderedDict()
            for i, ch in ((1, ch_in), (2, ch_out)):
                layers[f"{name}conv{i}"] = nn.Conv2d(ch, ch_out, 3, padding=1, bias=False)
                layers[f"{name}norm{i}"] = nn.BatchNorm2d(ch_out)
                layers[f"{name}relu{i}"] = nn.ReLU(inplace=True)
            return nn.Sequential(layers)

        for i in range(1, 5):
            ch = width * 2 ** (i - 1)
            setattr(self, f"encoder{i}", block(3 if i == 1 else ch // 2, ch, f"enc{i}"))
            setattr(self, f"upconv{i}", nn.ConvTranspose2d(ch * 2, ch, 2, stride=2))
            setattr(self, f"decoder{i}", block(ch * 2, ch, f"dec{i}"))
        self.bottleneck = block(width * 8, width * 16, "bottleneck")
        self.conv = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for i in range(1, 5):
            x = getattr(self, f"encoder{i}")(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for i in range(4, 0, -1):
            x = getattr(self, f"decoder{i}")(torch.cat((getattr(self, f"upconv{i}")(x), skips.pop()), 1))
        return torch.sigmoid(self.conv(x))


def test_pretrained_unet_matches_the_original_model():
    torch.manual_seed(0)
    reference = ReferenceUNet().eval()
    with patch("torch.hub.load_state_dict_from_url", return_value=reference.state_dict()):
        model = unet.unet_brain(pretrained=True).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), reference(x), atol=1e-6)


def test_pretrained_bert_matches_transformers():
    transformers = pytest.importorskip("transformers")
    bert = importlib.import_module("zae_engine.models.foundations.bert")
    torch.manual_seed(0)
    reference = transformers.BertModel(transformers.BertConfig()).eval()  # the configuration of bert-base-uncased
    with (
        patch.object(transformers.AutoModel, "from_pretrained", return_value=reference),
        patch.object(transformers.AutoTokenizer, "from_pretrained"),
    ):
        _, model = bert.bert_base(pretrained=True)
    model.eval()
    ids = torch.randint(1000, 30000, (3, 9))
    ids[:, 4], ids[0, 7:] = 102, 0  # two segments, and padding in the first sample
    segments = (torch.arange(9) > 4).long().repeat(3, 1)
    padding = ids == 0
    with torch.no_grad():
        expected = reference(ids, attention_mask=(~padding).long(), token_type_ids=segments).pooler_output
        assert torch.allclose(model(ids, src_key_padding_mask=padding), expected, atol=1e-5)


@pytest.mark.parametrize("n, parameters", [(18, 11689512), (34, 21797672), (50, 25557032), (101, 44549160)])
def test_resnets_have_the_published_size_apart_from_biases(n, parameters):
    with torch.device("meta"):
        model = getattr(resnet, f"resnet{n}")()
    biases = sum(m.bias.numel() for m in model.modules() if isinstance(m, nn.Conv2d) and m.bias is not None)
    assert sum(p.numel() for p in model.parameters()) - biases == parameters
