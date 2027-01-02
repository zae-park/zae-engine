"""Precision policy on CPU. FP16 uses a real CPU GradScaler with the device check replaced."""

from unittest.mock import Mock

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import PrecisionMixerAddon, mix_precision

X = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
BATCH = {"x": X}


class TinyTrainer(Trainer):
    factor = 1.0

    def train_step(self, batch):
        self.seen = self.model(batch["x"])
        return {"loss": self.seen.square().mean() * self.factor, "output": self.seen}

    def test_step(self, batch):
        self.grad_enabled = torch.is_grad_enabled()
        self.seen = self.model(batch["x"])
        return {"loss": self.seen.mean(), "output": self.seen}


def make(precision="auto", base=TinyTrainer, lr=0.1, **kwargs):
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    cls = base.add_on(PrecisionMixerAddon)
    return cls(model, torch.device("cpu"), "train", optimizer, log_bar=False, precision=precision, **kwargs)


@pytest.fixture
def fp16(monkeypatch):
    monkeypatch.setattr(mix_precision, "_supported", lambda mode, devices: True)

    def build(scale=1024.0, **kwargs):
        # The default scale of 65536 exceeds float16 and legitimately skips the first updates.
        trainer = make("fp16", **kwargs)
        set_scale(trainer, scale)
        return trainer

    return build


def set_scale(trainer, scale):
    trainer.scaler.load_state_dict({**trainer.scaler.state_dict(), "scale": scale})


def weights(trainer):
    return [p.detach().clone() for p in trainer.model.parameters()]


# Selection


def test_precision_by_method():
    trainer = make()
    assert trainer.active_precision == "fp32"
    trainer.set_precision(["fp16", "bf16"])
    assert trainer.active_precision == "bf16" and trainer.precision == ["bf16"]
    with pytest.raises(ValueError, match="not supported"):
        trainer.set_precision("fp16")
    assert trainer.active_precision == "bf16"  # unchanged by the error
    trainer.run(1, [BATCH])
    assert trainer.seen.dtype == torch.bfloat16
    trainer.set_precision("auto")
    trainer.run(1, [BATCH])
    assert trainer.seen.dtype == torch.float32


def test_method_trains_like_the_argument(fp16):
    by_argument, by_method = fp16(), make("fp32")
    by_method.set_precision("fp16")
    set_scale(by_method, 1024.0)
    scaler = by_method.scaler
    by_method.set_precision(["fp16", "fp32"])
    assert by_method.scaler is scaler  # the scale of the same precision is kept
    for trainer in (by_argument, by_method):
        trainer.run(2, [BATCH] * 3)
    assert all(torch.equal(a, b) for a, b in zip(weights(by_argument), weights(by_method)))
    by_method.set_precision("bf16")
    assert by_method.scaler is None


def test_precision_does_not_change_during_a_run():
    class Change(TinyTrainer):
        def train_step(self, batch):
            self.set_precision("bf16")

    trainer = make(base=Change)
    with pytest.raises(RuntimeError, match="during a run"):
        trainer.run(1, [BATCH])
    trainer.set_precision("bf16")


def test_precision_method_of_the_user_stays():
    own = type("Own", (TinyTrainer,), {"set_precision": lambda self: "mine"})
    trainer = make("bf16", base=own)
    assert trainer.set_precision() == "mine" and trainer.active_precision == "bf16"


@pytest.mark.parametrize(
    "request_, expected",
    [
        ("auto", ["fp32"]),
        ("fp32", ["fp32"]),
        ("bf16", ["bf16"]),
        (["fp16", "bf16", "fp32"], ["bf16", "fp32"]),
        (("fp16", "fp32", "fp32"), ["fp32"]),
    ],
)
def test_cpu_selection(caplog, request_, expected):
    trainer = make(request_)
    # Only a replaced preference is worth a message.
    assert [r.getMessage() for r in caplog.records] == [
        f"Training uses {expected[0]}, because fp16 is not supported on cpu."
    ] * ("fp16" in request_)
    assert trainer.precision == expected and trainer.active_precision == expected[0]
    assert trainer.scaler is None


@pytest.mark.parametrize("request_", ["fp16", ["fp16"]])
def test_unsupported_mode_fails_clearly(request_):
    with pytest.raises(ValueError, match="not supported on .*cpu"):
        make(request_)


@pytest.mark.parametrize("request_", ["float16", ["bf16", "x"], [], None, 16])
def test_invalid_requests(request_):
    with pytest.raises(ValueError, match="precision"):
        make(request_)


@pytest.mark.parametrize("native, expected", [((True, True), ["bf16", "fp16"]), ((True, False), ["fp16"])])
def test_cuda_auto_checks_every_device(monkeypatch, caplog, native, expected):
    current = []

    class Device:
        def __init__(self, device):
            self.index = device.index

        def __enter__(self):
            current.append(self.index)

        def __exit__(self, *args):
            pass

    def supported(including_emulation):
        assert including_emulation is False
        return native[current[-1]]

    monkeypatch.setattr(torch.cuda, "device", Device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    trainer = make("fp32")
    trainer.device = [torch.device("cuda:0"), torch.device("cuda:1")]
    assert trainer._determine_precision("auto") == expected
    message = "Training uses fp16, because bf16 is not supported on cuda:0, cuda:1."
    assert [r.getMessage() for r in caplog.records] == [message] * (expected == ["fp16"])
    assert trainer._determine_precision("fp16") == ["fp16"]
    trainer.device = [torch.device("cuda:0"), torch.device("cpu")]
    assert trainer._determine_precision("auto") == ["fp32"]


# FP32 and BF16


def test_fp32_matches_plain_trainer_including_clipping():
    plain_cls = TinyTrainer
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    plain = plain_cls(
        model,
        torch.device("cpu"),
        "train",
        torch.optim.SGD(model.parameters(), lr=0.1),
        log_bar=False,
        gradient_clip=0.01,
    )
    mixed = make("fp32", gradient_clip=0.01)
    for trainer in (plain, mixed):
        trainer.run(2, [BATCH], [BATCH])
    assert all(torch.equal(a, b) for a, b in zip(weights(plain), weights(mixed)))
    assert mixed.seen.dtype == torch.float32


def test_bf16_uses_bfloat16_without_scaler():
    trainer = make("bf16")
    trainer.metric_on_epoch_end = dict  # keeps the outputs
    before = weights(trainer)
    trainer.run(1, [BATCH], [BATCH])
    assert trainer.seen.dtype == torch.bfloat16 and trainer.scaler is None
    assert not trainer.grad_enabled
    assert all(p.dtype == torch.float32 for p in trainer.model.parameters())
    assert not torch.equal(before[0], weights(trainer)[0])
    # Logs stay usable by NumPy, which has no bfloat16.
    assert trainer.log_test["output"][0].numpy().dtype == "float32"
    assert trainer.inference([BATCH])[0].dtype == torch.float32


# FP16


def test_fp16_unscales_before_clipping(fp16):
    norms = []
    trainer = fp16(gradient_clip=0.5, lr=1.0)
    before = weights(trainer)
    original = trainer.optimizer.step

    def step(*args, **kwargs):
        norms.append(torch.cat([p.grad.flatten() for p in trainer.model.parameters()]).norm())
        return original(*args, **kwargs)

    trainer.optimizer.step = step
    trainer.run_batch(BATCH)
    assert trainer.seen.dtype == torch.float16
    assert trainer.scaler.get_scale() == 1024
    torch.testing.assert_close(norms[0], torch.tensor(0.5), atol=1e-3, rtol=0)
    change = torch.cat([(a - b).flatten() for a, b in zip(before, weights(trainer))]).norm()
    torch.testing.assert_close(change, torch.tensor(0.5), atol=1e-3, rtol=0)


def test_overflow_skips_update_counter_and_batch_scheduler(fp16):
    trainer = fp16(scheduler=Mock(), scheduler_step_on_batch=True, gradient_clip=1.0)
    before = weights(trainer)
    trainer.factor = float("inf")
    trainer.run(1, [BATCH])
    assert all(torch.equal(a, b) for a, b in zip(before, weights(trainer)))
    p = trainer.progress_checker
    assert (p.completed_epochs, p.consumed_batches, p.optimizer_updates) == (1, 1, 0)
    trainer.scheduler.step.assert_not_called()
    assert trainer.scaler.get_scale() == 512

    trainer.factor = 1.0
    trainer.run(1, [BATCH])
    assert p.optimizer_updates == 1
    trainer.scheduler.step.assert_called_once()
    assert not torch.equal(before[0], weights(trainer)[0])


def test_exhausted_scale_is_still_a_skipped_update(fp16):
    trainer = fp16(scale=1e-45)
    trainer.factor = float("nan")
    for _ in range(3):
        trainer.run_batch(BATCH)
    assert trainer.scaler.get_scale() == 0
    assert trainer.progress_checker.optimizer_updates == 0


def test_scaler_steps_and_updates_once_per_batch(fp16):
    trainer = fp16()
    for name in ("unscale_", "step", "update"):
        setattr(trainer.scaler, name, Mock(side_effect=getattr(trainer.scaler, name)))
    trainer.run(1, [BATCH, BATCH], [BATCH])
    for name in ("unscale_", "step", "update"):
        assert getattr(trainer.scaler, name).call_count == 2


def test_training_continues_after_a_batch_failed_between_unscale_and_update(fp16):
    trainer = fp16()
    original, trainer.optimizer.step = trainer.optimizer.step, Mock(side_effect=RuntimeError("step"))
    with pytest.raises(RuntimeError, match="step"):
        trainer.run_batch(BATCH)
    trainer.optimizer.step = original
    trainer.inference([BATCH])
    trainer.run_batch(BATCH)
    assert trainer.scaler.get_scale() == 1024
    assert trainer.progress_checker.optimizer_updates == 1


def test_fp16_loss_is_scaled_in_float32(fp16):
    class VectorLoss(TinyTrainer):
        def train_step(self, batch):
            return {"loss": self.model(batch["x"][:1]).square().reshape(1)}

    # The gradient fits into float16, but a one-element float16 loss times this scale does not.
    trainer = fp16(scale=4096.0, base=VectorLoss)
    trainer.model.bias.data.fill_(5.0)
    assert not torch.isfinite(torch.tensor([25.0], dtype=torch.float16) * torch.tensor(4096.0))
    trainer.run_batch({"x": torch.zeros(1, 2)})
    assert trainer.progress_checker.optimizer_updates == 1


def test_optimizer_can_still_skip_explicitly(fp16):
    trainer = fp16()
    trainer.optimizer.step = Mock(return_value=False)
    trainer.run_batch(BATCH)
    assert trainer.progress_checker.optimizer_updates == 0
    assert trainer.scaler.get_scale() == 1024


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("inside", [True, False])
def test_overridden_update_policy_is_respected(fp16, precision, inside):
    def policy(base):
        class Policy(base):
            allowed = False

            def _optimizer_step(self):
                return self.allowed and super()._optimizer_step()

        return Policy

    if inside:
        trainer = make(precision, base=policy(TinyTrainer))
    else:
        cls, model = policy(TinyTrainer.add_on(PrecisionMixerAddon)), torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer = cls(model, torch.device("cpu"), "train", optimizer, precision=precision)
    if precision == "fp16":
        set_scale(trainer, 1024.0)
    before = weights(trainer)
    for _ in range(2):
        trainer.run_batch(BATCH)
    assert trainer.progress_checker.optimizer_updates == 0
    assert all(torch.equal(a, b) for a, b in zip(before, weights(trainer)))
    trainer.allowed = True
    trainer.run_batch(BATCH)
    assert trainer.progress_checker.optimizer_updates == 1
    assert not all(torch.equal(a, b) for a, b in zip(before, weights(trainer)))


# Real hardware


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("mode, dtype", [("fp16", torch.float16), ("bf16", torch.bfloat16)])
def test_cuda_modes(mode, dtype):
    if mode == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Requires native BF16 support.")
    model = torch.nn.Linear(2, 1)
    device = torch.device("cuda:0")
    trainer = TinyTrainer.add_on(PrecisionMixerAddon)(
        model,
        device,
        "train",
        torch.optim.SGD(model.parameters(), lr=0.1),
        log_bar=False,
        gradient_clip=1.0,
        precision=mode,
    )
    if mode == "fp16":
        set_scale(trainer, 1024.0)
    trainer.run(2, [BATCH], [BATCH])
    assert trainer.seen.dtype == dtype and trainer.progress_checker.optimizer_updates == 2
    assert (trainer.scaler is not None) == (mode == "fp16")
