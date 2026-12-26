import itertools
import random

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import (
    AddOnBase,
    AddOnError,
    AddOnMerger,
    AddOnSpec,
    LifecycleAddon,
    MultiGPUAddon,
    PrecisionMixerAddon,
    StateManagerAddon,
)


class TinyTrainer(Trainer):
    def train_step(self, batch):
        return {"loss": self.model(batch["x"]).square().mean()}

    def test_step(self, batch):
        return self.train_step(batch)


def make(cls):
    model = torch.nn.Linear(1, 1)
    return cls(model, torch.device("cpu"), "train", torch.optim.SGD(model.parameters(), lr=0.1), log_bar=False)


def addon(id, **relations):
    """Legacy-style add-on whose logging override records its position in the super chain."""

    class Recorded(AddOnBase):
        addon_spec = AddOnSpec(id, **relations)

        @classmethod
        def apply(cls, base_cls):
            class Wrapped(base_cls):
                def logging(self, step_dict):
                    self.__dict__.setdefault("chain", []).append(id)
                    super().logging(step_dict)

            return Wrapped

    return Recorded


def ids(cls):
    return [spec.id for spec in cls.addon_specs()]


def resolved(*add_ons, base=TinyTrainer):
    return [a.addon_spec.id for a in AddOnMerger(base).resolve(*add_ons)]


# Order


def test_input_order_is_kept_without_relations():
    add_ons = [addon(name) for name in "cab"]
    for permutation in itertools.permutations(add_ons):
        assert AddOnMerger().resolve(*permutation) == permutation


def test_relations_reorder_for_every_input_permutation():
    add_ons = [
        addon("store", provides={"checkpoint"}),
        addon("notify", requires={"checkpoint"}),
        addon("audit", optional={"checkpoint"}, after={"notify"}),
        addon("first", before={"store"}),
    ]
    for permutation in itertools.permutations(add_ons):
        assert resolved(*permutation) == ["first", "store", "notify", "audit"]
        assert ids(TinyTrainer.add_on(*permutation)) == ["first", "store", "notify", "audit"]


def test_ties_follow_input_order():
    late = addon("late", after={"b"})
    assert resolved(late, addon("a"), addon("b"), addon("c")) == ["a", "b", "late", "c"]


def test_absent_optional_and_order_targets_are_ignored():
    assert resolved(addon("a", optional={"x"}, before={"y"}, after={"z"}, conflicts={"w"})) == ["a"]


def test_random_graphs_give_a_valid_deterministic_order_or_a_real_cycle():
    rng = random.Random(0)
    outcomes = set()
    for _ in range(300):
        names = list("abcde")
        after = {n: {m for m in names if m != n and rng.random() < 0.2} for n in names}
        add_ons = [addon(n, after=after[n]) for n in names]
        valid = [p for p in itertools.permutations(names) if all(p.index(m) < p.index(n) for n in p for m in after[n])]
        try:
            order = tuple(resolved(*add_ons))
        except AddOnError as e:
            assert not valid and "circular" in str(e)
            outcomes.add("cycle")
        else:
            # permutations() is lexicographic, so the first valid one is the stable tie-break.
            assert order == valid[0]
            outcomes.add("ordered")
    assert outcomes == {"cycle", "ordered"}


# Invalid combinations


@pytest.mark.parametrize(
    "add_ons, message",
    [
        ([addon("a", requires={"x"})], "'a' requires 'x', but no add-on provides it"),
        (
            [addon("a", provides={"x"}), addon("b", provides={"x"}), addon("c", requires={"x"})],
            r"'c' uses 'x', but \['a', 'b'\] all provide it",
        ),
        (
            [addon("a", provides={"x"}), addon("b", provides={"x"}), addon("c", optional={"x"})],
            r"'c' uses 'x', but \['a', 'b'\] all provide it",
        ),
        ([addon("a", exclusive={"x"}), addon("b", provides={"x"})], r"Only one add-on may provide 'x'"),
        ([addon("a"), addon("b", conflicts={"a"})], "'a' and 'b' are declared to conflict"),
        ([addon("a"), addon("a")], "'a' is already installed or listed twice"),
    ],
)
def test_invalid_combinations_fail_before_apply(add_ons, message):
    applied = []

    class Spy(AddOnBase):
        @classmethod
        def apply(cls, base_cls):
            applied.append(1)
            return base_cls

    with pytest.raises(AddOnError, match=message):
        TinyTrainer.add_on(Spy, *add_ons)
    with pytest.raises(AddOnError):
        TinyTrainer.add_on(Spy, *add_ons[::-1])
    assert not applied and ids(TinyTrainer) == []


def test_all_problems_are_reported_together():
    with pytest.raises(AddOnError) as e:
        AddOnMerger().resolve(addon("a", requires={"x"}), addon("b", conflicts={"a"}, requires={"y"}))
    assert str(e.value).count("\n- ") == 3
    assert isinstance(e.value, ValueError)


def test_cycle_message_lists_only_the_cycle():
    a = addon("a", provides={"x"}, after={"b"})
    b = addon("b", requires={"x"})
    downstream = addon("c", after={"a"})
    with pytest.raises(AddOnError) as e:
        AddOnMerger().resolve(downstream, a, b)
    assert "'a' is declared after 'b'" in str(e.value) and "'b' uses 'x' from 'a'" in str(e.value)
    assert "'c'" not in str(e.value)


def test_requiring_an_own_capability_is_rejected():
    with pytest.raises(ValueError, match="both provides and requires"):
        AddOnSpec("a", provides={"x"}, requires={"x"})


# Chained calls


def test_chained_calls_check_installed_addons():
    store, notify = addon("store", exclusive={"checkpoint"}), addon("notify", requires={"checkpoint"})
    first = TinyTrainer.add_on(store)
    assert ids(first.add_on(notify)) == ["store", "notify"]
    for bad in (store, addon("other", provides={"checkpoint"}), addon("x", conflicts={"store"})):
        with pytest.raises(AddOnError):
            first.add_on(bad)
    assert ids(first) == ["store"]
    with pytest.raises(AddOnError, match="conflict"):
        TinyTrainer.add_on(addon("x", conflicts={"y"})).add_on(addon("y"))


@pytest.mark.parametrize(
    "installed, new",
    [
        (addon("a"), addon("b", before={"a"})),
        (addon("a", after={"b"}), addon("b")),
        (addon("a", optional={"x"}), addon("b", provides={"x"})),
    ],
)
def test_installed_addons_are_never_moved(installed, new):
    with pytest.raises(AddOnError, match="single add_on call"):
        TinyTrainer.add_on(installed).add_on(new)
    assert ids(TinyTrainer.add_on(installed, new)) == ["b", "a"]


def test_addons_installed_inside_apply_are_checked():
    inner = addon("inner", exclusive={"x"})

    class Composite(AddOnBase):
        addon_spec = AddOnSpec("composite")

        @classmethod
        def apply(cls, base_cls):
            return base_cls.add_on(inner)

    assert ids(TinyTrainer.add_on(Composite, addon("b"))) == ["inner", "composite", "b"]
    with pytest.raises(AddOnError, match="'x'"):
        TinyTrainer.add_on(Composite, addon("b", provides={"x"}))


# Legacy add-ons


def legacy_factory():
    class Legacy(AddOnBase):
        @classmethod
        def apply(cls, base_cls):
            return type("Wrapped", (base_cls,), {})

    return Legacy


def test_legacy_classes_repeat_only_as_distinct_classes():
    first, second = legacy_factory(), legacy_factory()
    assert len(TinyTrainer.add_on(first, second).addon_specs()) == 2
    for call in (lambda: TinyTrainer.add_on(first, first), lambda: TinyTrainer.add_on(first).add_on(first)):
        with pytest.raises(AddOnError, match="listed twice"):
            call()


def test_undeclared_lifecycle_addons_with_one_name_are_rejected():
    def factory():
        class Same(LifecycleAddon):
            pass

        return Same

    with pytest.raises(ValueError, match="unique addon_spec"):
        make(TinyTrainer.add_on(factory(), factory()))


@pytest.mark.parametrize("result", [None, object, int])
def test_apply_must_return_a_subclass(result):
    class Broken(AddOnBase):
        @classmethod
        def apply(cls, base_cls):
            return result

    with pytest.raises(TypeError, match="Broken.apply must return a subclass"):
        TinyTrainer.add_on(Broken)


# Wrapping order and event order


def test_override_order_is_the_reverse_of_event_order():
    events = []

    def observer(id, **relations):
        class Observer(LifecycleAddon):
            addon_spec = AddOnSpec(id, **relations)

            def on_start(self, trainer, context):
                events.append(("start", id))

            def cleanup(self, trainer, context):
                events.append(("cleanup", id))

        return Observer

    trainer = make(TinyTrainer.add_on(addon("z", after={"y"}), addon("y"), observer("b", after={"a"}), observer("a")))
    assert ids(type(trainer)) == ["y", "z", "a", "b"]
    trainer.run(1, [{"x": torch.ones(1, 1)}])
    # The add-on applied last is outermost, so its override runs first and reaches the others through super().
    assert trainer.chain == ["z", "y"]
    assert events == [("start", "a"), ("start", "b"), ("cleanup", "b"), ("cleanup", "a")]


def test_builtin_combinations():
    for permutation in itertools.permutations([StateManagerAddon, PrecisionMixerAddon, MultiGPUAddon]):
        assert AddOnMerger(TinyTrainer).resolve(*permutation) == permutation
        assert issubclass(TinyTrainer.add_on(*permutation), TinyTrainer)
    with pytest.raises(AddOnError, match="'precision'"):
        TinyTrainer.add_on(PrecisionMixerAddon, addon("my.precision", provides={"precision"}))
