import dataclasses
from dataclasses import dataclass

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import (
    AddOnBase,
    AddOnSpec,
    HookResult,
    LifecycleAddon,
    MultiGPUAddon,
    PrecisionMixerAddon,
    StateManagerAddon,
    TrainingContext,
)

BATCH = {"x": torch.ones(2, 1)}
HOOKS = ["on_start", "on_epoch_start", "on_batch_end", "on_epoch_commit", "on_stop"]


class TinyTrainer(Trainer):
    def train_step(self, batch):
        return {"loss": self.model(batch["x"]).square().mean(), "output": self.model(batch["x"])}

    def test_step(self, batch):
        return {"loss": torch.tensor(3.0)}


def make(cls=TinyTrainer, **kwargs):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return cls(model, torch.device("cpu"), "train", optimizer, log_bar=False, **kwargs)


def recorder(name, events, results=None):
    """Lifecycle add-on class logging (name, hook, context). results maps a hook to a result or exception."""
    results = results or {}

    def hook(event):
        def call(self, trainer, context, *error):
            events.append((name, event, context, *error))
            outcome = results.get(event)
            if callable(outcome) and not isinstance(outcome, type):
                outcome = outcome(trainer, context)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        return call

    namespace = {event: hook(event) for event in (*HOOKS, "on_error", "cleanup")}
    return type(name, (LifecycleAddon,), {"addon_spec": AddOnSpec(name), **namespace})


def calls(events):
    return [(e[0], e[1]) for e in events]


# AddOnSpec


def test_spec_is_immutable_normalized_and_hashable():
    spec = AddOnSpec("a", provides=["x", "x"], exclusive=("y",))
    assert spec.provides == {"x", "y"} and spec.exclusive == {"y"}
    assert spec == AddOnSpec("a", provides={"x", "y"}, exclusive={"y"}) and len({spec, spec}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.id = "b"


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"id": ""}, ValueError),
        ({"id": "a b"}, ValueError),
        ({"id": 1}, TypeError),
        ({"id": "a", "requires": "checkpoint"}, TypeError),
        ({"id": "a", "provides": None}, TypeError),
        ({"id": "a", "provides": [1]}, TypeError),
        ({"id": "a", "provides": [""]}, ValueError),
        ({"id": "a", "conflicts": ["a"]}, ValueError),
        ({"id": "a", "before": ["b"], "after": ["b"]}, ValueError),
        ({"id": "a", "requires": ["b"], "optional": ["b"]}, ValueError),
    ],
)
def test_invalid_specs_rejected(kwargs, error):
    with pytest.raises(error):
        AddOnSpec(**kwargs)


# Composition and legacy compatibility


class LegacyAddon(AddOnBase):
    @classmethod
    def apply(cls, base_cls):
        class Wrapped(base_cls):
            def logging(self, step_dict):
                super().logging(step_dict)
                self.legacy_logs = getattr(self, "legacy_logs", 0) + 1

        return Wrapped


def test_specs_survive_chaining_without_touching_base_classes():
    first = TinyTrainer.add_on(LegacyAddon)
    both = first.add_on(StateManagerAddon, MultiGPUAddon)
    legacy = f"{__name__}.LegacyAddon"
    assert [s.id for s in both.addon_specs()] == [legacy, "zae.state_manager", "zae.multi_gpu"]
    assert [s.id for s in first.addon_specs()] == [legacy]
    assert TinyTrainer.addon_specs() == Trainer.addon_specs() == ()
    assert issubclass(both, first) and TinyTrainer.add_on() is TinyTrainer
    assert PrecisionMixerAddon.addon_spec.exclusive == {"precision"}


def test_apply_returning_shared_classes_never_leaks_specs():
    class Unchanged(AddOnBase):
        @classmethod
        def apply(cls, base_cls):
            return base_cls

    class Composite(AddOnBase):
        addon_spec = AddOnSpec("composite")

        @classmethod
        def apply(cls, base_cls):
            return base_cls.add_on(LegacyAddon)

    class Cached(AddOnBase):
        addon_spec = AddOnSpec("cached")
        classes = {}

        @classmethod
        def apply(cls, base_cls):
            return cls.classes.setdefault(base_cls, type("Wrapped", (base_cls,), {}))

    assert len(TinyTrainer.add_on(Unchanged).addon_specs()) == 1
    assert TinyTrainer.addon_specs() == ()
    assert [s.id for s in TinyTrainer.add_on(Composite).addon_specs()] == [f"{__name__}.LegacyAddon", "composite"]
    assert TinyTrainer.add_on(Cached) is TinyTrainer.add_on(Cached)
    assert [s.id for s in TinyTrainer.add_on(Cached).addon_specs()] == ["cached"]


def test_duck_typed_legacy_class_and_invalid_declaration():
    class Duck:
        apply = LegacyAddon.apply

    assert TinyTrainer.add_on(Duck).addon_specs()[0].id.endswith("<locals>.Duck")

    assert TinyTrainer.add_on(LegacyAddon()).addon_specs() == TinyTrainer.add_on(LegacyAddon).addon_specs()

    class Wrong(LegacyAddon):
        addon_spec = "wrong"

    with pytest.raises(TypeError, match="must be an AddOnSpec"):
        TinyTrainer.add_on(Wrong)


def test_legacy_and_lifecycle_addons_work_together():
    events = []
    trainer = make(TinyTrainer.add_on(LegacyAddon, recorder("a", events)))
    trainer.run(1, [BATCH])
    assert trainer.legacy_logs == 1
    assert ("a", "on_epoch_commit") in calls(events)


def test_options_are_forwarded_and_ambiguity_rejected():
    class Limit(LifecycleAddon):
        addon_spec = AddOnSpec("limit")

        def __init__(self, *, limit, factor=2):
            self.value = limit * factor

    cls = TinyTrainer.add_on(Limit)
    addons = dict(make(cls, limit=3)._lifecycle_addons)
    assert addons["limit"].value == 6
    with pytest.raises(TypeError, match="limit"):
        make(cls)

    class Other(Limit):
        addon_spec = AddOnSpec("other")

    with pytest.raises(ValueError, match="reuses options"):
        cls.add_on(Other)

    class HidesTrainerOption(LifecycleAddon):
        def __init__(self, *, log_bar=True):
            pass

    with pytest.raises(ValueError, match="log_bar.*Trainer"):
        TinyTrainer.add_on(HidesTrainerOption)
    with pytest.raises(ValueError, match="already installed"):
        cls.add_on(Limit)

    class Positional(LifecycleAddon):
        def __init__(self, value):
            pass

    with pytest.raises(TypeError, match="keyword-only"):
        TinyTrainer.add_on(Positional)


# Event order and context


def test_event_order_context_and_metrics():
    events = []

    class Metrics(TinyTrainer):
        def metric_on_epoch_end(self):
            return {"score": 0.5}

    trainer = make(Metrics.add_on(recorder("a", events), recorder("b", events)))
    trainer.run(1, [None, BATCH, BATCH], [BATCH])
    hooks = ["on_start", "on_epoch_start", "on_batch_end", "on_batch_end", "on_batch_end", "on_epoch_commit"]
    assert calls(events) == [(n, h) for h in hooks for n in "ab"] + [("b", "cleanup"), ("a", "cleanup")]

    a = [e[2] for e in events if e[0] == "a"]
    assert [(c.mode, c.completed_epochs, c.consumed_batches, c.optimizer_updates) for c in a] == [
        ("train", 0, 0, 0),
        ("train", 0, 0, 0),
        ("train", 0, 1, 1),
        ("train", 0, 2, 2),
        ("test", 0, 3, 2),
        ("train", 1, 3, 2),
        ("train", 1, 3, 2),
    ]
    assert (a[0].rank, a[0].world_size, a[0].stop_requested) == (0, 1, False)
    # Outputs with several values are not scalars.
    assert a[2].metrics.keys() == {"loss"} and a[4].metrics == {"loss": 3.0}
    assert a[5].metrics == {"train_score": 0.5, "test_score": 0.5, "loss": 3.0}


def test_context_is_a_read_only_snapshot():
    events = []
    trainer = make(TinyTrainer.add_on(recorder("a", events)))
    trainer.run(2, [BATCH])
    commits = [e[2] for e in events if e[1] == "on_epoch_commit"]
    assert [c.completed_epochs for c in commits] == [1, 2]
    with pytest.raises(dataclasses.FrozenInstanceError):
        commits[0].completed_epochs = 9
    with pytest.raises(TypeError):
        commits[0].metrics["loss"] = 0
    assert trainer.progress_checker.completed_epochs == 2


def test_test_mode_empty_epochs_and_direct_calls():
    events = []
    trainer = make(TinyTrainer.add_on(recorder("a", events)))
    trainer.run_batch(BATCH)
    trainer.run_epoch([BATCH])
    trainer.inference([BATCH])
    assert not events
    trainer.run(1, [None])
    assert [h for _, h in calls(events)] == ["on_start", "on_epoch_start", "cleanup"]
    events.clear()
    trainer.toggle("test")
    trainer.run(1, [BATCH])
    assert [h for _, h in calls(events)] == ["on_start", "on_epoch_start", "on_batch_end", "cleanup"]


def test_inference_during_run_emits_no_events():
    events = []

    def infer(trainer, context):
        assert trainer._run_state.paused
        trainer.inference([BATCH, BATCH])
        assert trainer._run_state.paused

    class InferOnBetter(TinyTrainer):
        def check_better(self, cur_epoch, cur_loss):
            self.inference([BATCH])
            return super().check_better(cur_epoch, cur_loss)

    trainer = make(InferOnBetter.add_on(recorder("a", events, {"on_epoch_commit": infer})))
    trainer.run(1, [BATCH])
    assert [h for _, h in calls(events)].count("on_batch_end") == 1


def test_batch_metrics_only_contain_values_of_that_batch():
    events = []

    class Sometimes(TinyTrainer):
        def train_step(self, batch):
            result = super().train_step(batch)
            if self.progress_checker.consumed_batches == 0:
                result["extra"] = 1
            return result

    make(Sometimes.add_on(recorder("a", events))).run(1, [BATCH, BATCH])
    batches = [e[2].metrics.keys() for e in events if e[1] == "on_batch_end"]
    assert batches == [{"loss", "extra"}, {"loss"}]


def test_inference_in_a_batch_hook_keeps_epoch_results():
    events, outputs = [], []

    class Outputs(TinyTrainer):
        def test_step(self, batch):
            return {"loss": torch.tensor(3.0), "output": torch.ones(1)}

        def metric_on_epoch_end(self):
            return {"batches": len(self.log_test["loss"])}

    def infer(trainer, context):
        outputs.append(trainer.inference([BATCH, BATCH]))

    trainer = make(Outputs.add_on(recorder("a", events, {"on_batch_end": infer})))
    trainer.run(1, [BATCH, BATCH], [BATCH])
    assert [len(o) for o in outputs] == [2, 2, 2]
    commit = next(e[2] for e in events if e[1] == "on_epoch_commit")
    assert commit.metrics == {"train_batches": 0.0, "test_batches": 1.0, "loss": 3.0}
    assert trainer.weight_buffer


# Payloads


@dataclass(frozen=True)
class Saved:
    path: str


def test_typed_payloads_are_namespaced_and_per_run():
    seen = []

    class Producer(LifecycleAddon):
        addon_spec = AddOnSpec("producer")
        payload_type = Saved

        def on_epoch_commit(self, trainer, context):
            return HookResult(payload=Saved(f"epoch{context.completed_epochs}"))

    class Consumer(LifecycleAddon):
        addon_spec = AddOnSpec("consumer")

        def on_start(self, trainer, context):
            seen.append(context.payload("producer", Saved))

        def on_epoch_commit(self, trainer, context):
            seen.append(context.payload("producer", Saved).path)
            assert context.payload("missing", Saved) is None
            with pytest.raises(TypeError, match="Saved"):
                context.payload("producer", int)

    trainer = make(TinyTrainer.add_on(Producer, Consumer))
    trainer.run(2, [BATCH])
    trainer.run(1, [BATCH])
    assert seen == [None, "epoch1", "epoch2", None, "epoch3"]


@pytest.mark.parametrize("result", [1, {"stop": "x"}, HookResult(payload=Saved("x"))])
def test_untyped_results_fail_and_still_clean_up(result):
    events = []
    trainer = make(TinyTrainer.add_on(recorder("a", events, {"on_batch_end": result})))
    with pytest.raises(TypeError, match="a.on_batch_end"):
        trainer.run(1, [BATCH])
    assert [h for _, h in calls(events)][-2:] == ["on_error", "cleanup"]


def test_empty_stop_reason_rejected():
    with pytest.raises(ValueError):
        HookResult(stop="")
    with pytest.raises(ValueError):
        make().request_stop("")


# Stop


@pytest.mark.parametrize(
    "hook, expected",
    [("on_start", (0, 0)), ("on_epoch_start", (0, 0)), ("on_batch_end", (0, 1)), ("on_epoch_commit", (1, 2))],
)
def test_stop_from_each_hook(hook, expected):
    events = []
    trainer = make(TinyTrainer.add_on(recorder("a", events, {hook: HookResult(stop=hook)}), recorder("b", events)))
    trainer.run(3, [BATCH, BATCH])
    progress = trainer.progress_checker
    assert (progress.completed_epochs, progress.consumed_batches) == expected
    assert calls(events)[-4:] == [("a", "on_stop"), ("b", "on_stop"), ("b", "cleanup"), ("a", "cleanup")]
    assert events[-1][2].stop_reason == hook and events[-1][2].stop_requested
    assert ("b", hook) in calls(events)


def test_interrupted_epoch_is_not_committed_and_next_run_continues():
    steps = []

    class Scheduler:
        def step(self):
            steps.append(1)

    def stop_first_run(trainer, context):
        return HookResult(stop="now") if context.mode == "test" and context.consumed_batches == 2 else None

    trainer = make(TinyTrainer.add_on(recorder("a", [], {"on_batch_end": stop_first_run})), scheduler=Scheduler())
    trainer.run(1, [BATCH], [BATCH, BATCH])
    assert trainer.progress_checker.completed_epochs == 0 and not steps and not trainer.weight_buffer
    assert trainer.mode == "train"
    trainer.run(1, [BATCH], [BATCH, BATCH])
    assert trainer.progress_checker.completed_epochs == 1 and steps == [1]


def test_stop_on_last_batch_commits_only_without_pending_validation():
    for valid, completed in ((None, 1), ([None], 1), ([BATCH], 0)):
        cls = TinyTrainer.add_on(recorder("a", [], {"on_batch_end": HookResult(stop="end")}))
        trainer = make(cls)
        trainer.run(5, [BATCH, None], valid)
        assert trainer.progress_checker.completed_epochs == completed


def test_request_stop_without_addons_keeps_first_reason_and_resets():
    class Stopping(TinyTrainer):
        def train_step(self, batch):
            assert self.request_stop("first") and self.request_stop("second")
            assert self._run_state.stop_reason == "first"
            return super().train_step(batch)

    trainer = make(Stopping)
    assert trainer.request_stop("idle") is False
    trainer.run(1, [BATCH, BATCH])
    trainer.run(1, [BATCH, BATCH])
    assert trainer.progress_checker.consumed_batches == 2
    assert trainer._run_state is None


# Errors and cleanup


@pytest.mark.parametrize("error", [RuntimeError("step"), KeyboardInterrupt()])
def test_errors_reach_every_addon_then_clean_up_once(error):
    events = []

    class Failing(TinyTrainer):
        def train_step(self, batch):
            raise error

    trainer = make(Failing.add_on(recorder("a", events), recorder("b", events)))
    with pytest.raises(type(error)) as caught:
        trainer.run(1, [BATCH])
    assert caught.value is error
    assert calls(events)[-4:] == [("a", "on_error"), ("b", "on_error"), ("b", "cleanup"), ("a", "cleanup")]
    assert events[-4][3] is error
    assert trainer._run_state is None


def test_failed_start_cleans_only_started_addons():
    events = []
    fail = recorder("b", events, {"on_start": RuntimeError("start")})
    trainer = make(TinyTrainer.add_on(recorder("a", events), fail, recorder("c", events)))
    with pytest.raises(RuntimeError, match="start"):
        trainer.run(1, [BATCH])
    assert calls(events) == [("a", "on_start"), ("b", "on_start"), ("a", "on_error"), ("a", "cleanup")]


def test_invalid_start_result_still_cleans_that_addon():
    events = []
    with pytest.raises(TypeError, match="a.on_start"):
        make(TinyTrainer.add_on(recorder("a", events, {"on_start": 1}))).run(1, [BATCH])
    assert calls(events) == [("a", "on_start"), ("a", "on_error"), ("a", "cleanup")]


def test_teardown_failures_do_not_hide_the_original_error():
    events = []
    broken = {"on_error": ValueError("handler"), "cleanup": ValueError("cleanup")}
    fail = recorder("c", events, {"on_batch_end": RuntimeError("original")})
    trainer = make(TinyTrainer.add_on(recorder("a", events, broken), recorder("b", events, broken), fail))
    with pytest.raises(RuntimeError, match="original") as caught:
        trainer.run(1, [BATCH])
    assert len(caught.value.__notes__) == 4
    assert [n for n, h in calls(events) if h == "cleanup"] == ["c", "b", "a"]


def test_cleanup_failure_after_success_is_raised_after_all_cleanups():
    events = []
    classes = [recorder(n, events, {"cleanup": ValueError(n)}) for n in "ab"]
    trainer = make(TinyTrainer.add_on(*classes))
    with pytest.raises(ValueError, match="b") as caught:
        trainer.run(1, [BATCH])
    assert "'a'" in caught.value.__notes__[0]
    assert ("a", "on_error") not in calls(events)
    assert [n for n, h in calls(events) if h == "cleanup"] == ["b", "a"]


def test_on_stop_failure_is_an_error():
    events = []
    results = {"on_batch_end": HookResult(stop="x"), "on_stop": RuntimeError("stop")}
    with pytest.raises(RuntimeError, match="stop"):
        make(TinyTrainer.add_on(recorder("a", events, results))).run(1, [BATCH])
    assert [h for _, h in calls(events)][-3:] == ["on_stop", "on_error", "cleanup"]


def test_nested_run_is_rejected():
    nested = recorder("a", [], {"on_batch_end": lambda trainer, context: trainer.run(1, [BATCH])})
    with pytest.raises(RuntimeError, match="nested"):
        make(TinyTrainer.add_on(nested)).run(1, [BATCH])


# Isolation and state


class Counter(LifecycleAddon):
    addon_spec = AddOnSpec("counter")
    state_version = 2

    def __init__(self):
        self.count = 0

    def on_batch_end(self, trainer, context):
        self.count += 1

    def state_dict(self):
        return {"count": self.count}

    def load_state_dict(self, state, version):
        self.count = state["count"] * (10 if version == 1 else 1)


def test_instances_do_not_share_addons_or_stops():
    cls = TinyTrainer.add_on(Counter)
    first, second = make(cls), make(cls)
    first.run(1, [BATCH, BATCH])
    assert first.addon_state_dict() == {"counter": {"version": 2, "state": {"count": 2}}}
    assert second.addon_state_dict() == {"counter": {"version": 2, "state": {"count": 0}}}


def test_state_versions_and_validation_before_any_change():
    stateless = recorder("other", [])
    trainer = make(TinyTrainer.add_on(Counter, stateless))
    saved = trainer.addon_state_dict()
    saved["counter"]["state"] = {"count": 4}
    trainer.load_addon_state_dict(saved)
    assert trainer.addon_state_dict() == saved
    trainer.load_addon_state_dict({"counter": {"version": 1, "state": {"count": 5}}, "x": None}, strict=False)
    assert trainer.addon_state_dict()["counter"]["state"] == {"count": 50}

    good = {"version": 2, "state": {"count": 1}}
    # Add-ons without state may be missing on either side.
    trainer.load_addon_state_dict({"counter": saved["counter"], "gone": {"version": 1, "state": {}}})
    assert trainer.addon_state_dict() == saved
    trainer.load_addon_state_dict({"counter": {"version": 1, "state": {"count": 5}}})
    for bad in (
        {"other": {"version": 1, "state": {}}},
        {"counter": good, "other": {"version": 1, "state": {}}, "x": good},
        {"counter": good, "other": {"version": 2, "state": {}}},
        {"counter": good, "other": {"version": True, "state": {}}},
        {"counter": good, "other": {"state": {}}},
    ):
        with pytest.raises(ValueError):
            trainer.load_addon_state_dict(bad)
        assert trainer.addon_state_dict()["counter"]["state"] == {"count": 50}
    with pytest.raises(ValueError, match="does not define"):
        trainer.load_addon_state_dict({"other": {"version": 1, "state": {"a": 1}}}, strict=False)


def test_context_reports_distributed_rank(monkeypatch):
    from zae_engine.trainer import _lifecycle

    monkeypatch.setattr(_lifecycle.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_lifecycle.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(_lifecycle.dist, "get_world_size", lambda: 2)
    events = []
    make(TinyTrainer.add_on(recorder("a", events))).run(1, [BATCH])
    assert isinstance(events[0][2], TrainingContext)
    assert (events[0][2].rank, events[0][2].world_size) == (1, 2)


def test_state_manager_checkpoint_exists_at_commit(tmp_path):
    def saved(trainer, context):
        assert (tmp_path / "model.ckpt").exists()

    cls = TinyTrainer.add_on(StateManagerAddon, recorder("a", [], {"on_epoch_commit": saved}))
    make(cls, save_path=str(tmp_path)).run(1, [BATCH])
