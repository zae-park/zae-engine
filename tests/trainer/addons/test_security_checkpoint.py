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


@pytest.mark.parametrize("invalid", ["false", "True", 0, 1, None, [], {}])
def test_legacy_opt_in_rejects_non_boolean(tmp_path, invalid):
    trainer = make_trainer(tmp_path)
    trainer.save_state()
    with (tmp_path / "optimizer.zae").open("wb") as stream:
        pickle.dump(trainer.optimizer.state_dict(), stream)
    with patch("zae_engine.trainer.addons.state_manager.pickle.load") as unsafe:
        with pytest.raises(TypeError, match="must be a boolean"):
            trainer.load_state(allow_legacy_pickle=invalid)
        unsafe.assert_not_called()


def make_chain_trainer(tmp_path, *, segment_lengths=(3, 3, 1), reverse=False, eta_min=0.001):
    from zae_engine.schedulers import CosineAnnealingScheduler, SchedulerChain, WarmUpScheduler

    model = nn.Linear(2, 2)
    optimizer = torch.optim.Adam(
        [{"params": [model.weight], "lr": 0.01}, {"params": [model.bias], "lr": 0.02}]
    )
    classes = [WarmUpScheduler, CosineAnnealingScheduler, WarmUpScheduler]
    if reverse:
        classes[:2] = reversed(classes[:2])
    scheduler = SchedulerChain(*(cls(optimizer, n, eta_min=eta_min) for cls, n in zip(classes, segment_lengths)))
    return SimpleTrainer.add_on(StateManagerAddon)(
        model=model, optimizer=optimizer, scheduler=scheduler, device=torch.device("cpu"), mode="train",
        save_path=str(tmp_path),
    )


def advance(trainer):
    trainer.optimizer.zero_grad()
    trainer.model(torch.ones(2, 2)).sum().backward()
    trainer.optimizer.step()
    trainer.scheduler.step()


@pytest.mark.parametrize("updates", [0, 1, 2, 3, 5, 6, 7])
def test_chain_checkpoint_resumes_same_rates_and_optimizer(tmp_path, updates):
    source = make_chain_trainer(tmp_path)
    for _ in range(updates):
        advance(source)
    source.save_state()
    # Direct restricted loader must accept the persisted state; not just a mock.
    state = torch.load(tmp_path / "scheduler.zae", map_location="cpu", weights_only=True)
    assert state["version"] == 1
    assert all(isinstance(record["state"], dict) for record in state["children"])

    restored = make_chain_trainer(tmp_path)
    children = restored.scheduler.schedulers
    with patch("zae_engine.trainer.addons.state_manager.pickle.load") as unsafe:
        restored.load_state()
        unsafe.assert_not_called()
    assert restored.scheduler.schedulers is children
    assert all(child.optimizer is restored.optimizer for child in children)
    assert restored.scheduler.optimizer is restored.optimizer
    for _ in range(source.scheduler.total_iters - updates + 2):
        assert source.scheduler.i_scheduler == restored.scheduler.i_scheduler
        assert source.scheduler._step_count == restored.scheduler._step_count
        assert source.scheduler.get_last_lr() == restored.scheduler.get_last_lr()
        assert [g["lr"] for g in source.optimizer.param_groups] == [g["lr"] for g in restored.optimizer.param_groups]
        advance(source)
        advance(restored)
        for p1, p2 in zip(source.model.parameters(), restored.model.parameters()):
            torch.testing.assert_close(p1, p2)


@pytest.mark.parametrize("kwargs", [
    {"segment_lengths": (2, 4, 1)}, {"reverse": True}, {"eta_min": 0.002}, {"segment_lengths": (3, 3)},
])
def test_chain_incompatible_topology_rejected_without_child_mutation(tmp_path, kwargs):
    source = make_chain_trainer(tmp_path)
    advance(source)
    restored = make_chain_trainer(tmp_path, **kwargs)
    before = restored.scheduler.state_dict()
    with pytest.raises(ValueError, match="do(es)? not match"):
        restored.scheduler.load_state_dict(source.scheduler.state_dict())
    assert restored.scheduler.state_dict() == before


def test_trusted_legacy_chain_migrates_without_replacing_children(tmp_path):
    source = make_chain_trainer(tmp_path)
    for _ in range(3):
        advance(source)
    source.save_state()
    legacy = source.scheduler.state_dict()["chain"]
    legacy["schedulers"] = source.scheduler.schedulers
    with (tmp_path / "scheduler.zae").open("wb") as stream:
        pickle.dump(legacy, stream)
    restored = make_chain_trainer(tmp_path)
    children = restored.scheduler.schedulers
    restored.load_state(allow_legacy_pickle=True)
    assert restored.scheduler.schedulers is children
    assert all(child.optimizer is restored.optimizer for child in children)
    assert restored.scheduler.get_last_lr() == source.scheduler.get_last_lr()
    restored.save_state()
    torch.load(tmp_path / "scheduler.zae", weights_only=True)


@pytest.mark.parametrize("field,value", [("i_scheduler", -1), ("_step_count", 0), ("optimizer", None)])
def test_chain_invalid_progress_or_fields_rejected(tmp_path, field, value):
    trainer = make_chain_trainer(tmp_path)
    before = trainer.scheduler.state_dict()
    invalid = trainer.scheduler.state_dict()
    invalid["chain"][field] = value
    with pytest.raises(ValueError):
        trainer.scheduler.load_state_dict(invalid)
    assert trainer.scheduler.state_dict() == before


def test_chain_rejects_child_optimizer_field(tmp_path):
    trainer = make_chain_trainer(tmp_path)
    before = trainer.scheduler.state_dict()
    invalid = trainer.scheduler.state_dict()
    invalid["children"][-1]["state"]["optimizer"] = None
    with pytest.raises(ValueError, match="child state"):
        trainer.scheduler.load_state_dict(invalid)
    assert trainer.scheduler.state_dict() == before


def legacy_076_state(chain, **torch_fields):
    """Raw chain state as written by zae-engine 0.7.6: child objects, no _last_lr, torch-dependent extras."""
    state = {k: v for k, v in chain.state_dict()["chain"].items() if k != "_last_lr"}
    return {**state, "schedulers": chain.schedulers, **torch_fields}


@pytest.mark.parametrize("torch_fields", [{"verbose": False}, {"_is_initial": False}])
@pytest.mark.parametrize("updates", [0, 2, 4])
def test_release_076_chain_state_resumes(tmp_path, torch_fields, updates):
    source = make_chain_trainer(tmp_path)
    for _ in range(updates):
        advance(source)
    source.save_state()
    with (tmp_path / "scheduler.zae").open("wb") as stream:
        pickle.dump(legacy_076_state(source.scheduler, **torch_fields), stream)
    restored = make_chain_trainer(tmp_path)
    restored.load_state(allow_legacy_pickle=True)
    for _ in range(source.scheduler.total_iters):
        assert restored.scheduler.get_last_lr() == source.scheduler.get_last_lr()
        assert [g["lr"] for g in source.optimizer.param_groups] == [g["lr"] for g in restored.optimizer.param_groups]
        advance(source)
        advance(restored)
    assert not torch_fields.keys() & restored.scheduler.state_dict()["chain"].keys()


def test_nested_076_chain_state_restores_active_rates(tmp_path):
    from zae_engine.schedulers import CosineAnnealingScheduler, SchedulerChain, WarmUpScheduler

    def build():
        optimizer = torch.optim.SGD([nn.Parameter(torch.ones(2))], lr=0.1)
        inner = SchedulerChain(WarmUpScheduler(optimizer, 2), CosineAnnealingScheduler(optimizer, 2))
        return optimizer, SchedulerChain(inner, WarmUpScheduler(optimizer, 3))

    optimizer, source = build()
    for _ in range(2):
        optimizer.step()
        source.step()
    expected = source.get_last_lr()
    state = legacy_076_state(source)
    del source.schedulers[0]._last_lr
    _, restored = build()
    restored.load_state_dict(state)
    assert restored.get_last_lr() == expected
    assert restored.schedulers[0].get_last_lr() == expected


def test_chain_state_ignores_unknown_torch_fields(tmp_path):
    source = make_chain_trainer(tmp_path)
    advance(source)
    state = source.scheduler.state_dict()
    state["chain"]["_future_torch_field"] = 1
    restored = make_chain_trainer(tmp_path)
    restored.scheduler.load_state_dict(state)
    assert restored.scheduler.get_last_lr() == source.scheduler.get_last_lr()
    assert not hasattr(restored.scheduler, "_future_torch_field")


@pytest.mark.parametrize("updates", [1, 3, 5])
def test_chain_with_torch_scheduler_child_resumes(updates):
    from zae_engine.schedulers import CosineAnnealingScheduler, SchedulerChain

    def build(total_iters=3):
        optimizer = torch.optim.SGD([nn.Parameter(torch.ones(2))], lr=0.1)
        first = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=total_iters)
        return optimizer, SchedulerChain(first, CosineAnnealingScheduler(optimizer, 4))

    def step(optimizer, scheduler):
        optimizer.step()
        scheduler.step()
        return optimizer.param_groups[0]["lr"]

    source = build()
    for _ in range(updates):
        step(*source)
    restored = build()
    restored[0].load_state_dict(source[0].state_dict())
    restored[1].load_state_dict(source[1].state_dict())
    for _ in range(7):
        assert step(*restored) == step(*source)
    with pytest.raises(ValueError, match="do not match"):
        build(total_iters=2)[1].load_state_dict(source[1].state_dict())
