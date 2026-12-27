"""Pretrained ResNets, without a download."""

from unittest.mock import patch

import pytest
import torch
import torchvision

from zae_engine.models.foundations import resnet


@pytest.mark.parametrize("n", [18, 34, 50, 101, 152])
def test_pretrained_matches_torchvision(n):
    torch.manual_seed(0)
    reference = getattr(torchvision.models, f"resnet{n}")()
    # Patched below get_state_dict, so its real signature is used.
    with patch("torchvision.models._api.load_state_dict_from_url", return_value=reference.state_dict()) as load:
        model = getattr(resnet, f"resnet{n}")(pretrained=True)
    (url,), options = load.call_args
    assert f"resnet{n}-" in url
    assert options == {"progress": True, "check_hash": True, "map_location": "cpu", "weights_only": True}
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), reference.eval()(x), atol=1e-4)


def test_pretrained_does_not_execute_code(tmp_path, monkeypatch):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return open, (str(marker), "w")

    url = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url
    folder = tmp_path / "hub" / "checkpoints"
    folder.mkdir(parents=True)
    torch.save({"conv1.weight": Payload()}, folder / url.rsplit("/", 1)[1])
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    with pytest.raises(Exception, match="[Ww]eights"):
        resnet.resnet18(pretrained=True)
    assert not marker.exists()
