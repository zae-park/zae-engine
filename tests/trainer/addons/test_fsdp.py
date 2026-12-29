"""MultiGPUAddon with strategy='fsdp'. CPU runs use two processes and Gloo. CUDA runs need two devices and NCCL."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zae_engine.models import EncoderBase
from zae_engine.trainer._sharding import check_device, layers_to_shard
from zae_engine.trainer.addons import CheckpointError, MultiGPUAddon, PrecisionMixerAddon, StateManagerAddon

from .test_mpu import CPU, close, tasks  # noqa: F401

LINEAR = {"fsdp_layers": [nn.Linear]}


def test_options_are_checked(tasks):
    for wrong in ({"strategy": "other"}, {"fsdp_layers": [nn.Linear]}, {"fsdp_options": {"x": 1}}):
        with pytest.raises(ValueError, match="strategy"):
            tasks.make(**wrong)
    with pytest.raises(ValueError, match="do not belong"):
        tasks.make(strategy="fsdp", ddp_options={"static_graph": True})
    with pytest.raises(ValueError, match="NCCL"):
        check_device(torch.device("cuda", 0), "gloo")
    with pytest.raises(ValueError, match="no layers of"):
        layers_to_shard(nn.Linear(1, 1), [nn.Conv1d])


def test_chosen_layers(tasks):
    model = tasks.Blocks()
    # Blocks 0 and 2 share a weight, so they stay with the rest.
    assert layers_to_shard(model) == [model.blocks[1]]
    encoder = nn.ModuleDict({"encoder": EncoderBase(8, 3, num_heads=2), "head": nn.Sequential(nn.Linear(8, 1))})
    assert layers_to_shard(encoder) == list(encoder["encoder"].layers)
    nested = nn.Sequential(nn.Sequential(nn.Sequential(nn.Linear(1, 1)), nn.ReLU()), nn.ModuleList([nn.Linear(1, 1)]))
    assert layers_to_shard(nested) == [nested[0][0], nested[0]]
    assert layers_to_shard(nested, [nn.Linear]) == [nested[1][0], nested[0][0][0]]


def test_same_results_as_one_process_and_ddp(tasks, tmp_path):
    one, ddp = tasks.make(devices=(CPU,)), tasks.make(norm=True)
    fsdp = tasks.make(tasks.Parts, strategy="fsdp", parts=str(tmp_path / "parts"), **LINEAR)
    model = fsdp.model
    # A second run continues optimizer states. The validation batches cannot be divided evenly.
    for _ in range(2):
        one.run(2, tasks.loader(batch_size=8), tasks.loader(23, 5))
        fsdp.run(2, tasks.loader(batch_size=4), tasks.loader(23, 5))
        close(tasks.outcome(fsdp), tasks.outcome(one))
    assert fsdp.model is model and type(model) is nn.Sequential and fsdp.test_metrics["samples"] == 23
    # Both processes hold about half of the parameters and of the two moments of AdamW.
    held = [json.loads(Path(tmp_path / f"parts{r}").read_text()) for r in (0, 1)]
    total = sum(p.numel() for p in model.parameters())
    assert sum(h[0] for h in held) == total and sum(h[1] for h in held) == 2 * total
    assert max(h[0] for h in held) < 0.65 * total and held[0][2] == [True, True, False, False, True]
    saved = torch.load(tmp_path / "parts.ckpt", weights_only=True)
    assert all(torch.equal(saved[k], v) for k, v in model.state_dict().items())
    fsdp.apply_weights()
    one.apply_weights()
    close(tasks.outcome(fsdp), tasks.outcome(one))
    assert len(torch.cat(fsdp.inference(tasks.loader(23, 5)))) == 23
    # Batch statistics of each process
    other = tasks.make(norm=True, strategy="fsdp")
    for trainer in (ddp, other):
        trainer.run(2, tasks.loader(shuffle=False), tasks.loader(23, 5))
    close(tasks.outcome(other), tasks.outcome(ddp))


@pytest.mark.parametrize("optimizer", ["AdamW", "Uneven", "SGD"])
def test_shared_and_frozen_parameters_and_optimizers(tasks, optimizer):
    cls = {"AdamW": None, "Uneven": tasks.Uneven, "SGD": Momentum}[optimizer]
    ddp, fsdp = (tasks.make(blocks=True, strategy=s, optimizer=cls) for s in ("ddp", "fsdp"))
    for _ in range(2):
        for trainer in (ddp, fsdp):
            trainer.run(1, tasks.loader(), tasks.loader(3, 4))  # one validation batch for two processes
        close(tasks.outcome(fsdp), tasks.outcome(ddp))
    for p, q in zip(ddp.model.parameters(), fsdp.model.parameters()):
        assert type(q) is nn.Parameter and ddp.optimizer.state[p].keys() == fsdp.optimizer.state[q].keys()
        for a, b in zip(ddp.optimizer.state[p].values(), fsdp.optimizer.state[q].values()):
            assert type(a) is type(b) and (torch.allclose(a, b, atol=1e-5) if isinstance(a, torch.Tensor) else a == b)
    assert fsdp.model.blocks[0][0].weight is fsdp.model.blocks[2][0].weight


class Momentum(torch.optim.SGD):
    def __init__(self, parameters, lr):
        super().__init__(parameters, lr=lr, momentum=0.9)


def test_checkpoints_load_with_either_strategy(tasks, tmp_path):
    def make(name, strategy, **options):
        path = {"save_path": str(tmp_path / name), "checkpoint_every": 1}
        return tasks.make(StateManagerAddon, blocks=True, strategy=strategy, **path, **options)

    full = make("full", "ddp")
    full.run(3, tasks.loader(), tasks.loader(23, 5))
    for first, second in (("ddp", "fsdp"), ("fsdp", "ddp"), ("fsdp", "fsdp")):
        name = first + second
        make(name, first).run(1, tasks.loader(), tasks.loader(23, 5))
        resumed = make(name, second, seed=9)
        resumed.load_checkpoint()
        resumed.run(2, tasks.loader(), tasks.loader(23, 5))
        close(tasks.outcome(resumed), tasks.outcome(full))
    files = [torch.load(tmp_path / name / "resume.ckpt", weights_only=True) for name in ("full", "fsdpfsdp")]
    assert files[0]["model"].keys() == files[1]["model"].keys()
    assert [s["exp_avg"].shape for s in files[0]["optimizer"]["state"].values()] == [
        s["exp_avg"].shape for s in files[1]["optimizer"]["state"].values()
    ]
    # The files of the best model
    best = make("fsdpfsdp", "ddp", seed=9)
    best.load_state()
    assert best.optimizer.state_dict()["state"]


def test_dropout_resumes_exactly(tasks, tmp_path):
    def make(name, **options):
        path = {"save_path": str(tmp_path / name), "checkpoint_every": 1}
        return tasks.make(StateManagerAddon, blocks=True, dropout=0.3, strategy="fsdp", **path, **options)

    full = make("full")
    full.run(2, tasks.loader(shuffle=True), tasks.loader(23, 5))
    make("half").run(1, tasks.loader(shuffle=True), tasks.loader(23, 5))
    resumed = make("half", seed=9)
    resumed.load_checkpoint()
    resumed.run(1, tasks.loader(shuffle=True), tasks.loader(23, 5))
    assert tasks.outcome(resumed) == tasks.outcome(full)


def test_test_mode(tasks):
    trainer = tasks.make(blocks=True, strategy="fsdp")
    trainer.run(1, tasks.loader(), tasks.loader(23, 5))
    after, metrics = tasks.outcome(trainer)["weights"], dict(trainer.test_metrics)
    trainer.toggle("test")
    trainer.run(1, tasks.loader(23, 5))
    assert tasks.outcome(trainer)["weights"] == after
    assert trainer.test_metrics == pytest.approx(metrics, abs=1e-6)


def test_mixed_precision(tasks):
    ddp, fsdp = (tasks.make(PrecisionMixerAddon, strategy=s, precision="bf16") for s in ("ddp", "fsdp"))
    for trainer in (ddp, fsdp):
        trainer.run(2, tasks.loader(), tasks.loader(23, 5))
    assert tasks.outcome(fsdp)["weights"] == pytest.approx(tasks.outcome(ddp)["weights"], abs=1e-3)


def test_compiled_model_trains_without_compilation(tasks):
    plain, compiled = tasks.make(strategy="fsdp"), tasks.make(strategy="fsdp")
    compiled.model = model = torch.compile(compiled.model, backend="aot_eager")
    plain.run(1, tasks.loader())
    compiled.run(1, tasks.loader())
    close(tasks.outcome(compiled), tasks.outcome(plain))
    assert compiled.model is model


def test_failure_keeps_the_trainer(tasks):
    trainer = tasks.make(strategy="fsdp")
    before = tasks.outcome(trainer)
    trainer.fault = ("raise", 1, 2)
    with pytest.raises(Exception, match="broken on rank 1"):
        trainer.run(1, tasks.loader())
    assert tasks.outcome(trainer) == before and type(trainer.optimizer.param_groups[0]["params"][0]) is nn.Parameter


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA devices.")
@pytest.mark.skipif(not torch.distributed.is_nccl_available(), reason="Requires NCCL.")
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_cuda(tasks, tmp_path, precision):
    devices = [torch.device("cuda", i) for i in range(2)]

    def make(name, **options):
        path = {"save_path": str(tmp_path / name), "checkpoint_every": 1}
        addons = (StateManagerAddon, PrecisionMixerAddon)
        return tasks.make(*addons, devices=devices, blocks=True, precision=precision, **path, **options)

    ddp, fsdp = make("ddp"), make("fsdp", strategy="fsdp")
    for trainer in (ddp, fsdp):
        trainer.run(2, tasks.loader(), tasks.loader(23, 5))
    tolerance = 1e-4 if precision == "fp32" else 1e-2
    weights = tasks.outcome(ddp)["weights"]
    assert tasks.outcome(fsdp)["weights"] == pytest.approx(weights, abs=tolerance)
    assert {p.device.type for p in fsdp.model.parameters()} == {"cpu"}
    resumed = make("fsdp", strategy="fsdp", seed=9)
    resumed.load_checkpoint()
    resumed.run(1, tasks.loader(), tasks.loader(23, 5))
    fsdp.run(1, tasks.loader(), tasks.loader(23, 5))
    assert tasks.outcome(resumed)["weights"] == pytest.approx(tasks.outcome(fsdp)["weights"], abs=tolerance)
