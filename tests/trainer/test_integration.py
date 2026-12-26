"""Built-in add-ons in every supported single-process combination, with a stand-in W&B client."""

import signal
import sys
from itertools import combinations, permutations
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import (
    AddOnError,
    MultiGPUAddon,
    PrecisionMixerAddon,
    SignalHandlerAddon,
    StateManagerAddon,
    WandBLoggerAddon,
)

ADDONS = (PrecisionMixerAddon, StateManagerAddon, SignalHandlerAddon, WandBLoggerAddon)
SUBSETS = [subset for n in range(len(ADDONS) + 1) for subset in combinations(ADDONS, n)]
RESUMABLE = [subset for subset in SUBSETS if StateManagerAddon in subset]
EPOCHS = 4

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
bf16 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)),
    reason="Requires a CUDA device with native bf16.",
)
TARGETS = {
    "cpu-fp32": (),
    "cpu-bf16": (),
    "cuda-fp32": (cuda,),
    "cuda-bf16": (bf16,),
    "cuda-fp16": (cuda,),
}


def names(addons):
    return "+".join(addon.__name__.removesuffix("Addon") for addon in addons) or "none"


def cases(subsets):
    """Every device and precision, where fp16 and bf16 need the precision add-on."""
    return [
        pytest.param(subset, *target.split("-"), marks=marks, id=f"{names(subset)}-{target}")
        for subset in subsets
        for target, marks in TARGETS.items()
        if PrecisionMixerAddon in subset or target.endswith("fp32")
    ]


class Task(Trainer):
    action_at, action = None, None

    def train_step(self, batch):
        if self.progress_checker.consumed_batches == self.action_at:
            self.action()
        x, y = batch
        return {"loss": (self.model(x) - y).square().mean()}

    test_step = train_step


@pytest.fixture
def runs(monkeypatch):
    """W&B runs opened by a stand-in client."""
    runs, client = [], SimpleNamespace(run=None)

    def init(**params):
        run = SimpleNamespace(id=params.get("id", f"run{len(runs)}"), logged=[], summary={}, exit_code=None)
        run.log = run.logged.append

        def finish(exit_code=0):
            assert run.exit_code is None
            run.exit_code, client.run = exit_code, None

        run.finish = finish
        runs.append(run)
        client.run = run
        return run

    client.init = init
    monkeypatch.setitem(sys.modules, "wandb", client)
    return runs


@pytest.fixture(autouse=True)
def handlers_are_restored():
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    yield
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before


def make(addons, path, device="cpu", precision="fp32", seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 3, 0.5)
    options = {}
    if PrecisionMixerAddon in addons:
        options["precision"] = precision
    if StateManagerAddon in addons:
        options.update(save_path=str(path), checkpoint_every=1)
    if WandBLoggerAddon in addons:
        options["web_logger"] = {"wandb": {"project": "p"}}
    trainer = Task.add_on(*addons)(
        model,
        torch.device(device),
        "train",
        optimizer,
        scheduler,
        log_bar=False,
        scheduler_step_on_batch=True,
        gradient_clip=0.5,
        **options,
    )
    torch.manual_seed(1)  # random parameters and shuffling must not depend on the add-ons
    return trainer


def loaders():
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(20, 3, generator=generator)
    data = TensorDataset(x, x.sum(1, keepdim=True))
    return DataLoader(data, batch_size=6, shuffle=True), DataLoader(data, batch_size=10)


def outcome(trainer):
    p = trainer.progress_checker
    return {
        "weights": torch.cat([v.flatten() for v in trainer.model.state_dict().values()]).tolist(),
        "lr": trainer.optimizer.param_groups[0]["lr"],
        "best": float(trainer.loss_buffer),
        "progress": (p.completed_epochs, p.consumed_batches, p.optimizer_updates),
    }


@pytest.mark.parametrize("addons, device, precision", cases(SUBSETS))
def test_addons_do_not_change_the_result(tmp_path, runs, addons, device, precision):
    # The reference only has the precision add-on, or none.
    minimal = make((PrecisionMixerAddon,) if precision != "fp32" else (), tmp_path / "ref", device, precision)
    minimal.run(EPOCHS, *loaders())
    trainer = make(addons, tmp_path / "run", device, precision)
    trainer.run(EPOCHS, *loaders())
    assert outcome(trainer) == outcome(minimal)
    assert trainer.stop_reason is None
    assert [run.exit_code for run in runs] == [0] * (WandBLoggerAddon in addons)
    assert (tmp_path / "run" / "resume.ckpt").exists() == (StateManagerAddon in addons)


@pytest.mark.parametrize("failure", ["stop", "error"])
@pytest.mark.parametrize("addons, device, precision", cases(RESUMABLE))
def test_interrupted_training_resumes_to_the_same_result(tmp_path, runs, addons, device, precision, failure):
    expected = make(addons, tmp_path / "ref", device, precision)
    expected.run(EPOCHS, *loaders())
    runs.clear()

    def interrupt():
        if failure == "error":
            raise RuntimeError("step")
        if SignalHandlerAddon in addons:
            signal.raise_signal(signal.SIGINT)
        else:
            first.request_stop("received SIGINT")

    first = make(addons, tmp_path / "run", device, precision)
    # Every epoch has 4 training and 2 validation batches. This is in the validation of the third epoch.
    first.action_at, first.action = 16, interrupt
    if failure == "error":
        with pytest.raises(RuntimeError, match="step"):
            first.run(EPOCHS, *loaders())
    else:
        first.run(EPOCHS, *loaders())
        assert first.stop_reason == "received SIGINT"
    assert first.progress_checker.completed_epochs == 2

    resumed = make(addons, tmp_path / "run", device, precision, seed=9)
    resumed.load_checkpoint()
    resumed.run(EPOCHS - resumed.progress_checker.completed_epochs, *loaders())
    assert outcome(resumed) == outcome(expected)
    if WandBLoggerAddon in addons:
        assert [run.id for run in runs] == ["run0", "run0"]
        assert [run.exit_code for run in runs] == [int(failure == "error"), 0]
        assert runs[0].summary == ({} if failure == "error" else {"stop_reason": "received SIGINT"})
        assert [values["epoch"] for run in runs for values in run.logged if "epoch" in values] == [1, 2, 3, 4]


@pytest.mark.parametrize("order", list(permutations(ADDONS)), ids=names)
def test_order_does_not_change_the_result(tmp_path, runs, order):
    results = []
    for addons in (ADDONS, order):
        trainer = make(addons, tmp_path / str(len(results)), precision="bf16")
        trainer.run(2, *loaders())
        results.append(outcome(trainer))
    assert results[0] == results[1]
    assert runs[0].logged == runs[1].logged


def test_checkpoint_moves_between_orders_and_addons(tmp_path, runs):
    make(ADDONS, tmp_path, precision="bf16").run(1, *loaders())
    make(ADDONS[::-1], tmp_path, precision="bf16").load_checkpoint()
    # The W&B run ID is state, so leaving out the logger has to be explicit.
    without = make(ADDONS[:3], tmp_path, precision="bf16")
    with pytest.raises(ValueError, match="zae.wandb_logger"):
        without.load_checkpoint()
    without.load_checkpoint(strict=False)
    assert without.progress_checker.completed_epochs == 1


def test_chained_calls_equal_one_call(tmp_path, runs):
    one, chained = Task.add_on(*ADDONS), Task
    for addon in ADDONS:
        chained = chained.add_on(addon)
    assert one.addon_specs() == chained.addon_specs()


@pytest.mark.parametrize("addon", [*ADDONS, MultiGPUAddon])
def test_builtin_addons_cannot_be_installed_twice(addon):
    with pytest.raises(AddOnError):
        Task.add_on(addon, addon)
    with pytest.raises(AddOnError):
        Task.add_on(addon).add_on(addon)
