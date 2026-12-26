"""Only trusted, explicitly opted-in legacy pickle is allowed."""
import pickle
from unittest.mock import patch
import zipfile

import pytest
import torch
from torch import nn

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import StateManagerAddon


class SimpleTrainer(Trainer):
    def train_step(self, batch):
        raise NotImplementedError

    def test_step(self, batch):
        raise NotImplementedError


def make_trainer(tmp_path, save_format="ckpt"):
    model = nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    return SimpleTrainer.add_on(StateManagerAddon)(
        model=model, optimizer=optimizer, scheduler=scheduler, device=torch.device("cpu"), mode="train",
        save_path=str(tmp_path), save_format=save_format,
    )


@pytest.mark.parametrize("save_format", ["ckpt", "safetensor"])
def test_new_state_files_and_roundtrip(tmp_path, save_format):
    trainer = make_trainer(tmp_path, save_format)
    trainer.optimizer.zero_grad()
    trainer.model(torch.randn(3, 2)).sum().backward()
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.save_state()
    model_before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    opt_before = trainer.optimizer.state_dict()
    lr_before = trainer.scheduler.get_last_lr()
    assert zipfile.is_zipfile(tmp_path / "optimizer.zae")
    assert zipfile.is_zipfile(tmp_path / "scheduler.zae")
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(10)
    trainer.optimizer.param_groups[0]["lr"] = 0.8
    trainer.scheduler.step()
    with patch("zae_engine.trainer.addons.state_manager.pickle.load") as unsafe:
        trainer.load_state()
        unsafe.assert_not_called()
    for k, v in trainer.model.state_dict().items():
        torch.testing.assert_close(v, model_before[k])
    assert trainer.optimizer.param_groups[0]["lr"] == opt_before["param_groups"][0]["lr"]
    assert trainer.scheduler.get_last_lr() == lr_before


def test_legacy_requires_explicit_opt_in_before_model_mutation(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.save_state()
    with (tmp_path / "optimizer.zae").open("wb") as stream:
        pickle.dump(trainer.optimizer.state_dict(), stream)
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(10)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    with patch("zae_engine.trainer.addons.state_manager.pickle.load") as unsafe:
        with pytest.raises(ValueError, match="allow_legacy_pickle=True"):
            trainer.load_state()
        unsafe.assert_not_called()
    for k, v in trainer.model.state_dict().items():
        torch.testing.assert_close(v, before[k])
    trainer.load_state(allow_legacy_pickle=True)
    trainer.save_state()
    assert zipfile.is_zipfile(tmp_path / "optimizer.zae")


def test_bad_zip_never_falls_back_to_pickle(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.save_state()
    with zipfile.ZipFile(tmp_path / "optimizer.zae", "w") as z:
        z.writestr("invalid.txt", "invalid state")
    with patch("zae_engine.trainer.addons.state_manager.pickle.load") as unsafe:
        with pytest.raises((RuntimeError, ValueError)):
            trainer.load_state(allow_legacy_pickle=True)
        unsafe.assert_not_called()


def test_apply_weights_calls_restricted_loader(tmp_path):
    trainer = make_trainer(tmp_path)
    path = tmp_path / "model.ckpt"
    trainer.save_model(str(path))
    with patch("zae_engine.trainer._trainer.torch.load", wraps=torch.load) as load:
        trainer.apply_weights(str(path))
    assert load.call_args.kwargs["weights_only"] is True
