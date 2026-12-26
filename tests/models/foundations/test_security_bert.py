"""BERT loader contract without downloading models or importing optional clients."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import importlib

import pytest


@pytest.mark.parametrize("pretrained", [False, True])
def test_bert_pretrained_trust_boundary(pretrained):
    bert = importlib.import_module("zae_engine.models.foundations.bert")
    tokenizer = MagicMock()
    backend = MagicMock()
    backend.state_dict.return_value = {}
    model = MagicMock()
    model.state_dict.return_value = {}
    auto_tokenizer = MagicMock()
    auto_tokenizer.from_pretrained.return_value = tokenizer
    auto_model = MagicMock()
    auto_model.from_pretrained.return_value = backend
    shim = SimpleNamespace(AutoTokenizer=auto_tokenizer, AutoModel=auto_model)
    with patch.dict("sys.modules", {"transformers": shim}), patch.object(bert, "BertEmbedding"), patch.object(
        bert, "EncoderBase"
    ), patch.object(bert, "BertBase", return_value=model):
        assert bert.bert_base(pretrained=pretrained) == (tokenizer, model)
    auto_tokenizer.from_pretrained.assert_called_once_with(
        "bert-base-uncased", clean_up_tokenization_spaces=True, trust_remote_code=False
    )
    if pretrained:
        auto_model.from_pretrained.assert_called_once_with(
            "bert-base-uncased", trust_remote_code=False, use_safetensors=True
        )
    else:
        auto_model.from_pretrained.assert_not_called()
