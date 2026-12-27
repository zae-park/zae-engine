from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from zae_engine.trainer import ProgressChecker, Trainer
from zae_engine.trainer.addons import AddOnBase


BATCH = {"x": torch.ones(2, 1)}


class TinyTrainer(Trainer):
    def train_step(self, batch):
        assert self.model.training
        return {"loss": self.model(batch["x"]).square().mean()}

    def test_step(self, batch):
        assert not self.model.training and not torch.is_grad_enabled()
        return {"loss": torch.tensor(3.0), "output": self.model(batch["x"])}


def make_trainer(cls=TinyTrainer, **kwargs):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return cls(model, torch.device("cpu"), "train", optimizer, log_bar=False, **kwargs)


def counts(trainer):
    p = trainer.progress_checker
    return p.completed_epochs, p.consumed_batches, p.optimizer_updates


def test_no_scheduler_empty_batches_repeated_runs_and_legacy_adapter():
    t = make_trainer(scheduler_step_on_batch=True)
    for loader in ([], [None, (), {}, [], torch.empty(0)]):
        t.run(1, loader)
    assert counts(t) == (0, 0, 0)
    t.run(1, [None, BATCH], [BATCH])
    t.run(1, [BATCH])
    p = t.progress_checker
    assert isinstance(p, ProgressChecker)
    assert counts(t) == (2, 3, 2)
    assert (p.get_epoch(), p.get_step()) == (3, 4)
    p.set_epoch(6)
    assert counts(t) == (5, 3, 2)
    p.init_state()
    assert counts(t) == (0, 0, 0)


def test_test_mode_never_commits_or_optimizes():
    t = make_trainer(scheduler=Mock())
    t.toggle("test")
    t.optimizer.step = Mock()
    t.run(2, [BATCH], [BATCH])
    assert t.mode == "test" and counts(t) == (0, 2, 0)
    t.optimizer.step.assert_not_called()
    t.scheduler.step.assert_not_called()
    assert not t.weight_buffer


def test_update_boundaries_order_and_explicit_skip():
    events = []
    t = make_trainer(scheduler=Mock(), scheduler_step_on_batch=True, gradient_clip=0.1)
    for name in ("_transfer_batch", "_forward_loss", "_backward", "_clip_gradients", "_optimizer_step", "logging"):
        original = getattr(t, name)

        def trace(*args, method=original, label=name):
            events.append(label)
            return method(*args)

        setattr(t, name, trace)
    t.scheduler.step.side_effect = lambda **kw: events.append(("schedule", kw, counts(t)))
    t.run(1, [BATCH], custom=7)
    assert events == [
        "_transfer_batch", "_forward_loss", "_backward", "_clip_gradients", "_optimizer_step",
        ("schedule", {"custom": 7}, (0, 0, 1)), "logging",
    ]
    t._optimizer_step = lambda: False
    t.run(1, [BATCH])
    assert counts(t) == (2, 2, 1)
    assert t.scheduler.step.call_count == 1


def test_epoch_scheduler_after_validation_before_checkpoint():
    t = make_trainer(scheduler=Mock())
    events = []
    t.scheduler.step.side_effect = lambda **kw: events.append(("scheduler", kw, counts(t), t.mode))
    t.check_better = lambda cur_epoch, cur_loss: events.append(("checkpoint", cur_epoch, cur_loss, counts(t)))
    t.run(1, [BATCH], [BATCH], metric=9)
    assert events == [
        ("scheduler", {"metric": 9}, (0, 2, 1), "train"),
        ("checkpoint", 0, 3.0, (1, 2, 1)),
    ]


@pytest.mark.parametrize("batch", [True, False])
def test_plateau_receives_current_loss_or_explicit_metric(batch):
    t = make_trainer(scheduler_step_on_batch=batch)
    t.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(t.optimizer)
    t.model.weight.data.fill_(1)
    t.model.bias.data.zero_()
    t.run(1, [BATCH], [BATCH])
    assert t.scheduler.best == (1.0 if batch else 3.0)
    t.run(1, [BATCH], metrics=0.25)
    assert t.scheduler.best == 0.25


def test_none_validation_batches_fall_back_to_training_loss():
    t = make_trainer()
    t.run(1, [BATCH], [None])
    assert t.loss_buffer == float(t.loss_history_train[0])
    assert counts(t) == (1, 1, 1)


@pytest.mark.parametrize("failure", ["train_step", "test_step", "_optimizer_step", "_step_scheduler"])
def test_failure_restores_modes_and_does_not_commit(failure):
    t = make_trainer(scheduler=Mock())
    t.model.eval()
    setattr(t, failure, Mock(side_effect=RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        t.run(1, [BATCH], [BATCH])
    assert t.mode == "train" and not t.model.training
    assert t.progress_checker.completed_epochs == 0
    assert t.progress_checker.optimizer_updates == int(failure in ("test_step", "_step_scheduler"))
    t.scheduler.step.assert_not_called()
    assert not t.weight_buffer


def test_inference_restores_modes_after_exception():
    t = make_trainer()
    t.test_step = Mock(side_effect=RuntimeError("bad input"))
    with pytest.raises(RuntimeError, match="bad input"):
        t.inference([BATCH])
    assert t.mode == "train" and t.model.training


def test_legacy_subclass_and_apply_only_addon():
    calls = []

    class Legacy(TinyTrainer):
        def run_epoch(self, loader, **kwargs):
            calls.append("epoch")
            super().run_epoch(loader, **kwargs)

        def run_batch(self, batch, **kwargs):
            calls.append("batch")
            super().run_batch(batch, **kwargs)

    class Logger(AddOnBase):
        @classmethod
        def apply(cls, base_cls):
            class Extended(base_cls):
                def logging(self, step_dict):
                    calls.append("log")
                    super().logging(step_dict)

            return Extended

    composed = Legacy.add_on(Logger)
    assert issubclass(composed, Legacy)
    t = make_trainer(composed)
    t.run(1, [BATCH], [BATCH])
    assert calls == ["epoch", "batch", "log"] * 2
    assert counts(t) == (1, 2, 1)


def test_batch_scheduler_failure_keeps_successful_update_and_restores_mode():
    t = make_trainer(scheduler=Mock(), scheduler_step_on_batch=True)
    t.model.eval()
    t.scheduler.step.side_effect = RuntimeError("schedule failed")
    with pytest.raises(RuntimeError, match="schedule failed"):
        t.run_batch(BATCH)
    assert counts(t) == (0, 0, 1)
    assert not t.model.training


def test_batch_optimizer_failure_does_not_schedule():
    t = make_trainer(scheduler=Mock(), scheduler_step_on_batch=True)
    t.optimizer.step = Mock(side_effect=RuntimeError("optimizer failed"))
    with pytest.raises(RuntimeError, match="optimizer failed"):
        t.run(1, [BATCH])
    t.scheduler.step.assert_not_called()
    assert counts(t) == (0, 0, 0)


def test_custom_scheduler_type_error_is_not_retried():
    t = make_trainer(scheduler=Mock())
    t.scheduler.step.side_effect = TypeError("custom metric")
    with pytest.raises(TypeError, match="custom metric"):
        t.run(1, [BATCH], score=1)
    t.scheduler.step.assert_called_once_with(score=1)
    assert counts(t) == (0, 1, 1)


def test_legacy_batch_override_without_super_still_commits_epoch():
    class Legacy(TinyTrainer):
        def run_batch(self, batch, **kwargs):
            self.logging({"loss": torch.tensor(2.0)})
            self.progress_checker.update_step()

    t = make_trainer(Legacy)
    t.run(1, [BATCH])
    assert counts(t) == (1, 1, 0)
    assert t.loss_buffer == 2.0


def test_epoch_scheduler_runs_once_per_nonempty_epoch():
    t = make_trainer()
    t.scheduler = torch.optim.lr_scheduler.StepLR(t.optimizer, step_size=1, gamma=0.5)
    t.run(2, [None, BATCH, BATCH], [BATCH])
    t.run(1, [None])
    assert t.optimizer.param_groups[0]["lr"] == pytest.approx(0.025)
    assert counts(t) == (2, 6, 4)


def test_tensor_batch_preserves_batch_dimension_and_optimizer_skip():
    t = make_trainer(scheduler=Mock(), scheduler_step_on_batch=True)
    t.train_step = lambda batch: {"loss": t.model(batch).sum()}
    t.optimizer.step = Mock(return_value=False)
    t.run_batch(torch.ones(3, 1))
    t.scheduler.step.assert_not_called()
    assert counts(t) == (0, 1, 0)


def test_checkpoint_indices_follow_completed_epochs_across_empty_passes_and_runs():
    class AlternatingLoader:
        def __init__(self):
            self.passes = iter([[None], [BATCH], [], [BATCH], [BATCH]])

        def __len__(self):
            return 1

        def __iter__(self):
            return iter(next(self.passes))

    t = make_trainer(scheduler=Mock())
    t.progress_checker.set_epoch(4)
    indices = []
    t.check_better = lambda cur_epoch, cur_loss: indices.append((cur_epoch, counts(t)[0]))
    loader = AlternatingLoader()
    t.run(4, loader)
    t.run(1, loader)
    assert indices == [(3, 4), (4, 5), (5, 6)]
    assert t.scheduler.step.call_count == 3
    assert counts(t) == (6, 3, 3)


@pytest.mark.parametrize("per_batch", [True, False])
def test_all_skipped_updates_still_complete_nonempty_epoch(per_batch):
    t = make_trainer(scheduler=Mock(), scheduler_step_on_batch=per_batch)
    t._optimizer_step = Mock(return_value=False)
    t.run(1, [BATCH, BATCH], [BATCH], custom=42)
    assert counts(t) == (1, 3, 0)
    assert t._optimizer_step.call_count == 2
    if per_batch:
        t.scheduler.step.assert_not_called()
    else:
        t.scheduler.step.assert_called_once_with(custom=42)
    t.run(1, [None])
    assert t.scheduler.step.call_count == int(not per_batch)


@pytest.mark.parametrize("batch", [
    {"x": torch.empty(0, 1), "metadata": "empty"},
    (torch.empty(0, 1), torch.empty(0)),
    {"nested": [{"x": torch.empty(0, 1)}], "scale": torch.tensor(1)},
])
def test_empty_tensor_containers_do_not_enter_task(batch):
    t = make_trainer(scheduler=Mock())
    t.train_step = Mock(side_effect=AssertionError("empty batch reached training"))
    t.run_batch(batch)
    t.run(1, [batch])
    assert counts(t) == (0, 0, 0)
    t.scheduler.step.assert_not_called()


@pytest.mark.parametrize("batch", [
    {"x": BATCH["x"], "boxes": torch.empty(0, 4)},
    (torch.empty(0), torch.ones(2)),
    torch.empty(3, 0),
    {"scale": torch.tensor(1)},
    {"task": "metadata only"},
])
def test_custom_tasks_keep_mixed_or_ambiguous_inputs(batch):
    t = make_trainer()
    t.train_step = lambda _: {"loss": t.model.weight.sum()}
    t.run(1, [batch])
    assert counts(t) == (1, 1, 1)


def test_custom_empty_batch_policy_can_accept_zero_length_input():
    class Task(TinyTrainer):
        def _empty_batch(self, batch):
            return batch is None

        def train_step(self, batch):
            return {"loss": self.model.weight.sum()}

    t = make_trainer(Task)
    t.run(1, [{"x": torch.empty(0, 2)}])
    assert counts(t) == (1, 1, 1)


@pytest.mark.parametrize("mode", ["train", "test"])
def test_direct_epoch_restores_entry_modes_if_metric_fails(mode):
    t = make_trainer()
    t.toggle(mode)
    t.model.train(mode == "test")

    def fail_metric():
        t.toggle()
        raise RuntimeError("metric failed")

    t.metric_on_epoch_end = fail_metric
    with pytest.raises(RuntimeError, match="metric failed"):
        t.run_epoch([BATCH])
    assert t.mode == mode
    assert t.model.training == (mode == "test")
    assert counts(t) == (0, 1, int(mode == "train"))


def test_apply_weights_restores_the_best_epoch():
    class Losses(TinyTrainer):
        def test_step(self, batch):
            curve = [2.0, 1.0, 3.0, 4.0]
            return {"loss": torch.tensor(curve[self.progress_checker.completed_epochs])}

        def check_better(self, cur_epoch, cur_loss):
            better = super().check_better(cur_epoch, cur_loss)
            if better:
                self.expected = {k: v.clone() for k, v in self.model.state_dict().items()}
            return better

    t = make_trainer(Losses)
    t.run(4, [BATCH], [BATCH])
    assert t.weight_buffer["epoch"] == [0, 1]
    assert len(t.weight_buffer["weight"]) == 1
    assert not torch.equal(t.model.weight, t.expected["weight"])
    t.apply_weights()
    for key, value in t.model.state_dict().items():
        assert torch.equal(value, t.expected[key])
    # Training on must not change the stored copy.
    t.run_batch(BATCH)
    assert torch.equal(t.weight_buffer["weight"][-1]["weight"], t.expected["weight"])


@pytest.mark.parametrize("as_type", [str, torch.device])
def test_cuda_device_with_and_without_index(monkeypatch, as_type):
    # The real set_device rejects a device without an index, also on machines without CUDA.
    with pytest.raises(ValueError, match="index"):
        torch.cuda.set_device(torch.device("cuda"))
    selected = []
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    for name in ("cuda", "cuda:1", "cpu"):
        holder = SimpleNamespace()
        Trainer._set_device(holder, as_type(name))
        assert holder.device == [torch.device(name)]
    assert selected == [torch.device("cuda:1")]
