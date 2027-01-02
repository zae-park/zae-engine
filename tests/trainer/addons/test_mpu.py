"""Distributed training with two processes. CPU runs use Gloo. CUDA runs are skipped without suitable devices."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    DistributedSampler,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

import zae_engine
from zae_engine.trainer import _distributed as distributed
from zae_engine.trainer.addons import (
    CheckpointError,
    MLflowLoggerAddon,
    MultiGPUAddon,
    PrecisionMixerAddon,
    SignalHandlerAddon,
    StateManagerAddon,
    WandBLoggerAddon,
)

CPU = torch.device("cpu")
HERE = Path(__file__).resolve().parent
PATHS = os.pathsep.join([str(Path(zae_engine.__file__).parents[1]), str(HERE)])


@pytest.fixture
def tasks(monkeypatch):
    # New processes copy sys.path, and have to find the module under the same name.
    monkeypatch.syspath_prepend(str(HERE))
    import distributed_tasks

    return distributed_tasks


def close(a, b):
    assert a["weights"] == pytest.approx(b["weights"], abs=2e-6)
    assert a["best"] == pytest.approx(b["best"], rel=1e-5)
    assert (a["lr"], a["progress"]) == (b["lr"], b["progress"])
    for x, y in zip(a["metrics"], b["metrics"]):
        assert x == pytest.approx(y, abs=1e-5)


# Data


@pytest.mark.parametrize("size", [1, 2, 7, 24, 25, 31])
@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("shuffle", [False, True])
def test_training_shards_are_even_and_complete(size, world, shuffle):
    shards = [distributed.ShardSampler(size, 4, r, world, shuffle, False, even=True) for r in range(world)]
    lists = [list(s) for s in shards]
    assert {len(x) for x in lists} == {len(shards[0])}
    joined = [i for row in zip(*lists) for i in row]
    assert set(joined) == set(range(size)) and len(joined) - size < world
    if not shuffle:
        assert joined[:size] == list(range(size))
    elif size > 6:
        assert joined[:size] != list(range(size))
        for s in shards:
            s.seed = 1
        assert [list(s) for s in shards] != lists


@pytest.mark.parametrize("size", [1, 4, 7, 24, 25, 31])
@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("drop_last", [False, True])
def test_evaluation_shards_keep_the_original_batches(size, world, drop_last):
    expected = list(BatchSampler(SequentialSampler(range(size)), 4, drop_last))
    ranks = []
    for r in range(world):
        sampler = distributed.ShardSampler(size, 4, r, world, False, drop_last, even=False)
        assert len(list(sampler)) == len(sampler)
        ranks.append(list(BatchSampler(sampler, 4, drop_last)))
    assert [ranks[k % world][k // world] for k in range(len(expected))] == expected
    assert sum(map(len, ranks)) == len(expected)


def test_loader_options_are_kept(tasks):
    source = tasks.loader(shuffle=True, num_workers=1, prefetch_factor=3, persistent_workers=True, timeout=5)
    shard = distributed.shard_loader(source, 1, 2, even=True)
    for name in ("batch_size", "num_workers", "prefetch_factor", "persistent_workers", "timeout", "collate_fn"):
        assert getattr(shard, name) == getattr(source, name)
    own = DataLoader(range(8), sampler=DistributedSampler(range(8), 2, 1))
    assert distributed.shard_loader(own, 1, 2, even=True) is own


class Stream(IterableDataset):
    def __iter__(self):
        return iter(range(4))


@pytest.mark.parametrize(
    "loader",
    [
        [1, 2],
        DataLoader(Stream()),
        DataLoader(range(4), batch_size=None),
        DataLoader(range(4), batch_sampler=[[0, 1], [2, 3]]),
        DataLoader(range(4), sampler=[0, 1]),
        DataLoader(range(4), sampler=RandomSampler(range(4), replacement=True)),
        DataLoader(range(4), sampler=RandomSampler(range(4), num_samples=2)),
    ],
)
def test_loaders_that_cannot_be_divided_are_rejected(tasks, loader):
    with pytest.raises(ValueError, match="cannot divide"):
        tasks.make().run(1, loader)
    with pytest.raises(ValueError, match="valid_loader"):
        tasks.make().run(1, tasks.loader(), loader)


# Construction and launching


def test_devices_and_options_are_checked(tasks):
    cuda = [torch.device("cuda:0"), torch.device("cuda:0")]
    for devices in (cuda, [torch.device("cuda"), torch.device("cuda:1")]):
        with pytest.raises(ValueError, match="own CUDA device"):
            tasks.make(devices=devices)
    with pytest.raises(ValueError, match="timeout"):
        tasks.make(timeout=0)
    trainer = tasks.make()
    trainer.optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters())
    with pytest.raises(ValueError, match="do not belong"):
        trainer.run(1, tasks.loader())


def test_classes_are_rebuilt_from_importable_parts(tasks):
    made = tasks.Task.add_on(StateManagerAddon, MultiGPUAddon).add_on(tasks.Events)
    recipe = distributed.class_recipe(made)
    assert recipe == (tasks.Task, [StateManagerAddon, MultiGPUAddon, tasks.Events])
    assert distributed.build_class(recipe).addon_specs() == made.addon_specs()

    class Local(tasks.Task):
        pass

    with pytest.raises(TypeError, match="torchrun"):
        distributed.class_recipe(Local.add_on(MultiGPUAddon))


def test_objects_that_cannot_be_sent_fail_clearly(tasks):
    with pytest.raises(TypeError, match="cannot be sent"):
        tasks.make().run(1, tasks.loader(collate_fn=lambda x: x))


def test_one_device_needs_no_processes(tasks, monkeypatch):
    monkeypatch.setattr(distributed, "launch_workers", None)
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for device in (CPU, [CPU]):
        trainer = tasks.Task.add_on(MultiGPUAddon)(model, device, "train", optimizer, log_bar=False)
        trainer.run(1, tasks.loader(), tasks.loader())
        assert trainer.progress_checker.completed_epochs == 1


def test_device_under_torchrun(tasks, monkeypatch):
    names = {"RANK": 5, "WORLD_SIZE": 8, "LOCAL_RANK": 1, "MASTER_ADDR": "localhost", "MASTER_PORT": 1}
    for name, value in names.items():
        monkeypatch.setenv(name, str(value))
    cls = tasks.Task.add_on(MultiGPUAddon)
    a, b = torch.device("cuda:3"), torch.device("cuda:4")
    assert cls._local_device([torch.device("cuda")]) == torch.device("cuda:1")
    assert cls._local_device([a, b]) == b
    assert cls._local_device([a]) == a
    monkeypatch.setenv("LOCAL_RANK", "2")
    with pytest.raises(ValueError, match="local rank 2"):
        cls._local_device([a, b])


# Training


def test_two_processes_equal_one_with_the_doubled_batch(tasks):
    one, two = tasks.make(devices=(CPU,)), tasks.make()
    model = two.model
    # A second run continues optimizer states, and the validation batches cannot be divided evenly.
    for _ in range(2):
        one.run(2, tasks.loader(batch_size=8), tasks.loader(23, 5))
        two.run(2, tasks.loader(batch_size=4), tasks.loader(23, 5))
        close(tasks.outcome(two), tasks.outcome(one))
    assert two.model is model and two.test_metrics["samples"] == 23
    two.apply_weights()
    one.apply_weights()
    close(tasks.outcome(two), tasks.outcome(one))
    assert len(torch.cat(two.inference(tasks.loader(23, 5)))) == 23


def test_compiled_model_equals_the_original(tasks, tmp_path):
    options = {"save_path": str(tmp_path), "checkpoint_every": 1}
    original, compiled = tasks.make(norm=True), tasks.make(StateManagerAddon, norm=True, **options)
    names = original.model.state_dict().keys()
    compiled.model = model = torch.compile(compiled.model, backend="aot_eager")
    for trainer in (original, compiled):
        trainer.run(2, tasks.loader(), tasks.loader(23, 5))
    close(tasks.outcome(compiled), tasks.outcome(original))
    assert compiled.model is model
    state = torch.load(tmp_path / "resume.ckpt", weights_only=True)["model"]
    assert state.keys() == torch.load(tmp_path / "model.ckpt", weights_only=True).keys() == names
    # Continue without compilation.
    resumed = tasks.make(StateManagerAddon, norm=True, seed=5, **options)
    resumed.load_checkpoint()
    for trainer in (original, resumed):
        trainer.run(1, tasks.loader(), tasks.loader(23, 5))
    close(tasks.outcome(resumed), tasks.outcome(original))


def test_lost_compilation_is_reported(tasks):
    trainer = tasks.make()
    trainer.model.compile(backend="aot_eager")
    with pytest.warns(UserWarning, match="without compilation"):
        trainer.run(1, tasks.loader())


def test_test_mode_and_batch_norm(tasks):
    trainer = tasks.make(norm=True)
    trainer.run(1, tasks.loader(shuffle=True), tasks.loader(23, 5))
    after, metrics = tasks.outcome(trainer)["weights"], dict(trainer.test_metrics)
    trainer.toggle("test")
    trainer.run(1, tasks.loader(23, 5))
    assert tasks.outcome(trainer)["weights"] == after
    # Validation used the statistics of rank 0 on every rank, so evaluating the returned model gives the same.
    assert trainer.test_metrics == pytest.approx(metrics, abs=1e-6)


FAKE_WANDB = """
import json, os
run = None
class Run:
    def __init__(self, id=None, **kwargs):
        self.id, self.summary = id or "first", {}
    def write(self, *values):
        with open(os.environ["FAKE_WANDB"], "a") as stream:
            stream.write(json.dumps([os.getpid(), self.id, *values]) + "\\n")
    def log(self, values):
        if "epoch" in values:
            self.write("epoch", values["epoch"])
    def finish(self, exit_code=0):
        global run
        run = None
        self.write("finish", exit_code)
def init(**kwargs):
    global run
    run = Run(**kwargs)
    return run
"""


def test_stop_on_one_rank_and_resume_with_all_addons(tasks, tmp_path, monkeypatch):
    (tmp_path / "wandb.py").write_text(FAKE_WANDB)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    monkeypatch.setenv("FAKE_WANDB", str(tmp_path / "log"))

    def make(name, seed=0):
        return tasks.make(
            StateManagerAddon,
            PrecisionMixerAddon,
            WandBLoggerAddon,
            tasks.Events,
            dropout=0.3,
            seed=seed,
            precision="bf16",
            save_path=str(tmp_path / name),
            checkpoint_every=1,
            web_logger={"wandb": {}},
            events=str(tmp_path / name),
        )

    train, valid = tasks.loader(shuffle=True), tasks.loader(23, 5)
    full = make("full")
    full.run(4, train, valid)
    first = make("half")
    first.fault = ("stop", 1, 14)  # in the third epoch, only on rank 1
    first.run(4, train, valid)
    assert first.stop_reason == "rank 1" and first.progress_checker.completed_epochs == 2
    resumed = make("half", seed=9)
    resumed.load_checkpoint()
    resumed.run(2, train, valid)
    assert tasks.outcome(resumed) == tasks.outcome(full)

    # The best model has no prefix of the DDP wrapper.
    best = torch.load(tmp_path / "full" / "model.ckpt", weights_only=True)
    assert best.keys() == full.model.state_dict().keys()
    # Both ranks saw the same metrics, stop and cleanup.
    events = [(tmp_path / f"half{r}").read_text().splitlines() for r in (0, 1)]
    assert events[0] == events[1]
    assert [json.loads(line)[0] for line in events[0]] == ["commit"] * 2 + ["stop", "cleanup"] + ["commit"] * 2 + [
        "cleanup"
    ]
    # Only one process per run logged, and the resumed run continued the same W&B run.
    log = [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]
    assert len({line[0] for line in log}) == 3 and {line[1] for line in log} == {"first"}
    assert [line[2:] for line in log[5:]] == [
        ["epoch", 1],
        ["epoch", 2],
        ["finish", 0],
        ["epoch", 3],
        ["epoch", 4],
        ["finish", 0],
    ]


def test_checkpoint_with_another_number_of_processes(tasks, tmp_path):
    options = {"save_path": str(tmp_path), "checkpoint_every": 1}
    two = tasks.make(StateManagerAddon, dropout=0.3, **options)
    two.run(1, tasks.loader(shuffle=True))
    one = tasks.make(StateManagerAddon, devices=(CPU,), dropout=0.3, **options)
    one.load_checkpoint()
    one.run(1, tasks.loader(shuffle=True))
    two.load_checkpoint()
    two.run(1, tasks.loader(shuffle=True))
    assert (one.progress_checker.completed_epochs, two.progress_checker.completed_epochs) == (2, 3)


def test_gradients_averaged_on_cpu_equal_those_of_ddp(tasks, tmp_path):
    torch.multiprocessing.spawn(tasks.reduced, (str(tmp_path),), nprocs=2)


def test_what_crashes_pytorch_on_windows_is_known_or_rejected(monkeypatch):
    cuda, model = torch.device("cuda:0"), torch.nn.Linear(1, 1)
    monkeypatch.setattr(sys, "platform", "win32")
    assert distributed.gloo_crashes(cuda, "gloo") and not distributed.gloo_crashes(CPU, "gloo")
    monkeypatch.setattr(sys, "platform", "linux")
    assert not distributed.gloo_crashes(cuda, "gloo")
    distributed.check_reducible(model, {"find_unused_parameters": False, "gradient_as_bucket_view": True})
    for option in ("find_unused_parameters", "static_graph"):
        with pytest.raises(ValueError, match=option):
            distributed.check_reducible(model, {option: True})
    with pytest.raises(ValueError, match="SyncBatchNorm"):
        distributed.check_reducible(torch.nn.Sequential(torch.nn.SyncBatchNorm(1)), {})


def samples(trainer):
    return sorted(x for output in trainer.log_train["first"] for x in output.tolist())


@pytest.mark.parametrize("shuffle", [False, True])
def test_distributed_sampler_made_for_one_rank_is_divided(tasks, shuffle):
    trainer, data = tasks.make(), tasks.data(16)
    sampler = DistributedSampler(data, num_replicas=2, rank=0, shuffle=shuffle)
    trainer.show_samples = True
    trainer.run(1, DataLoader(data, batch_size=4, sampler=sampler))
    assert samples(trainer) == list(range(16))
    # Also as validation data, whose log replaces the one of training.
    trainer.run(1, tasks.loader(), DataLoader(data, 4, sampler=sampler))
    assert sorted(x for output in trainer.log_test["first"] for x in output.tolist()) == list(range(16))
    assert sampler.rank == 0


def test_distributed_sampler_of_a_started_process_has_to_match(tasks):
    data = tasks.data(8)

    class Own(DistributedSampler):
        pass

    for cls in (DistributedSampler, Own):
        loader = DataLoader(data, 4, sampler=cls(data, 2, 1))
        distributed.check_loader(loader, "loader", (1, 2))
        for position in ((0, 2), (1, 4)):
            with pytest.raises(ValueError, match="this process has rank"):
                distributed.check_loader(loader, "loader", position)
    with pytest.raises(ValueError, match="torchrun"):
        distributed.check_loader(loader, "loader")


def test_batchwise_plateau_generators_workers_and_optimizer_extras(tasks, tmp_path):
    trainer = tasks.make(tasks.Report, report=str(tmp_path / "report"), scheduler_step_on_batch=True)
    model = trainer.model
    model.register_buffer("table", torch.arange(6.0).reshape(2, 3).t())  # not contiguous
    trainer.optimizer = tasks.Tracked(model.parameters(), lr=0.1)
    trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, factor=0.5, patience=0)
    trainer.show_samples = True
    generator = torch.Generator().manual_seed(5)
    loader = tasks.loader(shuffle=True, generator=generator, num_workers=1, persistent_workers=True)
    list(loader)  # its worker keeps running
    orders = []
    for _ in range(2):
        trainer.run(1, loader)
        orders.append(torch.cat(list(trainer.log_train["first"])).tolist())
    # The order advances with the generator of the user, as with one process.
    assert sorted(orders[0]) == sorted(orders[1]) == list(range(24)) and orders[0] != orders[1]
    # All ranks used the same mean loss for the learning rate, and still have the same weights.
    reports = [(tmp_path / f"report{r}").read_text() for r in (0, 1)]
    assert reports[0] == reports[1]
    assert trainer.optimizer.param_groups[0]["lr"] < 0.1
    assert trainer.optimizer.param_groups[0]["hooks"] == 6
    assert model.table.tolist() == [[0, 3], [1, 4], [2, 5]]
    assert trainer.loader is loader


@pytest.mark.parametrize("late", ["stop", "signal"])
def test_stop_at_the_very_end_is_not_lost(tasks, tmp_path, late):
    if late == "signal" and os.name == "nt":
        pytest.skip("Windows cannot send SIGTERM to a handler of another process.")
    trainer = tasks.make(SignalHandlerAddon, tasks.Report, report=str(tmp_path / "report"), late=late)
    trainer.run(1, tasks.loader())
    reason = "late" if late == "stop" else "received SIGTERM"
    assert trainer.stop_reason == reason and trainer.progress_checker.completed_epochs == 1
    if late == "stop":
        for r in (0, 1):
            assert json.loads((tmp_path / f"report{r}").read_text().splitlines()[-1]) == reason


def test_cuda_storages_follow_the_rank():
    location = distributed.restore_to(torch.device("meta"))
    storage = torch.ones(2).untyped_storage()
    assert location(storage, "cuda:0").device.type == "meta"
    assert location(storage, "cpu").device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_cuda_tensors_of_the_trainer_follow_the_rank(tasks):
    trainer = tasks.make(devices=[torch.device("cuda:0")] * 2, backend="gloo")
    trainer.weight = torch.ones(1, device="cuda:0")
    trainer.run(1, tasks.loader())
    assert trainer.progress_checker.completed_epochs == 1


# Failures


@pytest.mark.parametrize(
    "kind, message",
    [("error", "broken on rank 1"), ("exit", "Rank 1 ended with exit code 7"), ("stuck", "broken on rank 1")],
)
def test_failure_on_one_rank_ends_all(tasks, tmp_path, kind, message):
    trainer = tasks.make(tasks.Events, events=str(tmp_path / "events"))
    trainer.fault = (kind, 1, 4)
    before = tasks.outcome(trainer)
    start = time.monotonic()
    with pytest.raises(Exception, match=message):
        trainer.run(3, tasks.loader())
    assert time.monotonic() - start < 60
    assert tasks.outcome(trainer) == before
    assert json.loads((tmp_path / "events0").read_text().splitlines()[-1]) == ["cleanup"]
    trainer.fault = None
    trainer.run(1, tasks.loader())
    assert trainer.progress_checker.completed_epochs == 1


def test_failed_write_on_rank_zero_ends_all(tasks, tmp_path):
    addons = (StateManagerAddon, tasks.BrokenSave, tasks.Events)
    trainer = tasks.make(*addons, save_path=str(tmp_path), events=str(tmp_path / "events"))
    with pytest.raises(Exception, match="disk full"):
        trainer.run(1, tasks.loader())
    assert json.loads((tmp_path / "events1").read_text().splitlines()[0]) == ["error", "RuntimeError"]


class StuckProcess:
    """A process that failed but does not end, such as one waiting in NCCL."""

    exitcode, sentinel = None, 0


def test_reported_error_ends_the_wait(tmp_path):
    launch = distributed.Launch(str(tmp_path), [CPU, CPU], None, None)
    assert launch.failure(1) is None
    try:
        raise ArithmeticError("first")
    except ArithmeticError:
        launch.report_failure(1)
    processes = [StuckProcess(), StuckProcess()]
    distributed._wait(processes, launch, None)
    assert "ArithmeticError: first" in launch.failure(1)[2]


class LateExit:
    """A process that the system removes only after another rank noticed the lost connection."""

    def __init__(self, rank, launch, code):
        self.pid, self.sentinel, self.exitcode, self.code = rank + 1, 0, None, code
        self.launch, self.rank = launch, rank

    def start(self):
        if self.code is None:
            try:
                raise RuntimeError("connection closed")
            except RuntimeError:
                self.launch.report_failure(self.rank)

    def join(self, timeout=None):
        self.exitcode = 1 if self.code is None else self.code

    def is_alive(self):
        return self.exitcode is None


@pytest.mark.parametrize(
    "code, message", [(7, "Rank 1 ended with exit code 7\nRank 0 failed:"), (distributed.ABANDONED, "Rank 0 failed:")]
)
def test_silent_exit_is_named_even_if_another_rank_reports_first(monkeypatch, code, message):
    class Context:
        RawValue = staticmethod(lambda kind, value: SimpleNamespace(value=value))
        Process = staticmethod(lambda target, args: LateExit(*args, code if args[0] else None))

    monkeypatch.setattr(distributed.mp, "get_context", lambda method: Context)
    with pytest.raises(Exception, match="connection closed") as error:
        distributed.launch_workers({}, [CPU, CPU], SimpleNamespace(stop_reason=None))
    assert str(error.value).startswith(message)


def test_empty_batch_on_one_rank_is_an_error_instead_of_a_deadlock(tasks):
    with pytest.raises(Exception, match="differ between ranks"):
        tasks.make().run(1, tasks.loader(collate_fn=tasks.drop_second))


def test_checkpoints_of_other_distributed_runs_are_rejected(tasks, tmp_path, monkeypatch):
    from zae_engine.trainer.addons import state_manager

    monkeypatch.setattr(state_manager.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(state_manager.dist, "get_world_size", lambda: 2)
    trainer = tasks.make(StateManagerAddon, devices=(CPU,), save_path=str(tmp_path))
    with pytest.raises(CheckpointError, match="MultiGPUAddon"):
        trainer.save_checkpoint()


# Other ways to start and stop


def run_script(arguments, on_line=lambda process, line: None, timeout=150, env=None):
    isolated = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(
        [sys.executable, *map(str, arguments)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONPATH": PATHS, "OMP_NUM_THREADS": "1", "USE_LIBUV": "0", **(env or {})},
        **isolated,
    )

    def kill():
        process.kill() if os.name == "nt" else os.killpg(process.pid, signal.SIGKILL)

    killer = threading.Timer(timeout, kill)
    killer.start()
    output = ""
    try:
        for line in process.stdout:
            output += line
            on_line(process, line)
        return process.wait(), output
    finally:
        killer.cancel()


def test_script_without_main_guard_fails_with_the_explanation_of_python(tmp_path):
    script = tmp_path / "script.py"
    script.write_text("import distributed_tasks as t\nt.make().run(1, t.loader())\n")
    code, output = run_script([script])
    assert code == 1 and "freeze_support" in output and "can only join" not in output, output


# torchrun of PyTorch 2.13 does not start on Windows. It creates its store with libuv, which that build lacks, and
# ignores USE_LIBUV=0. Processes started with the same environment variables cover the code of this package there.
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
@pytest.mark.parametrize("launcher", ["processes"] if os.name == "nt" else ["processes", "torchrun"])
def test_processes_started_outside(tmp_path, launcher, strategy):
    script = [HERE / "distributed_tasks.py", "launched", tmp_path, strategy]
    if launcher == "torchrun":
        done = [run_script(["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", *script])]
    else:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            shared = {"WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(free.getsockname()[1])}
        ranks = [{**shared, "RANK": r, "LOCAL_RANK": r} for r in "01"]
        with ThreadPoolExecutor() as pool:
            done = list(pool.map(lambda env: run_script(script, env=env), ranks))
    assert all(code == 0 for code, _ in done), "\n".join(output for _, output in done)
    results = [json.loads((tmp_path / f"launched{r}").read_text()) for r in (0, 1)]
    assert results[0] == results[1]
    full, resumed = results[0]
    assert full == resumed and full["progress"] == [4, 12]
    # Files are written by rank 0 only, also between runs.
    assert [p.name for p in tmp_path.glob("manual*")] == ["manual0"]
    messages = [(tmp_path / f"disagree{r}").read_text() for r in (0, 1)]
    assert messages[0] == messages[1] and "completed epochs: [2, 0]" in messages[0]


@pytest.mark.parametrize("name", ["SIGINT"] if os.name == "nt" else ["SIGINT", "SIGTERM"])
def test_signal_stops_all_processes_together(tmp_path, name):
    def send(process, line):
        if line.startswith("READY") and os.name != "nt":
            # A terminal sends Ctrl+C to every process, kill sends SIGTERM only to the first.
            os.killpg(process.pid, signal.SIGINT) if name == "SIGINT" else process.send_signal(signal.SIGTERM)

    code, output = run_script([HERE / "distributed_tasks.py", "interrupted", tmp_path], send)
    assert code == 0, output
    assert f"STOPPED received {name} 1" in output, output
    assert "RESUMABLE 1" in output, output


@pytest.mark.skipif(os.name == "nt", reason="Checks processes with POSIX signals.")
def test_workers_end_with_the_starting_process(tmp_path):
    workers = []

    def kill(process, line):
        if line.startswith("READY"):
            workers.append(int(line.split()[1]))
            process.kill()

    run_script([HERE / "distributed_tasks.py", "interrupted", tmp_path], kill, timeout=60)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(workers[0], 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail("A worker outlived the process that started it.")


# CUDA


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("devices", ["shared", "separate"])
def test_cuda_training_and_resume(tasks, tmp_path, precision, devices):
    if devices == "separate" and torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices.")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Requires native bf16.")
    # Two processes on one device need Gloo. This checks everything except NCCL and real parallelism.
    options = {"backend": "gloo"} if devices == "shared" else {}
    devices = [torch.device("cuda", i if devices == "separate" else 0) for i in range(2)]

    def make(name, devices=devices, dropout=0.3, **options):
        path = {"save_path": str(tmp_path / name), "checkpoint_every": 1}
        return tasks.make(
            StateManagerAddon,
            PrecisionMixerAddon,
            devices=devices,
            dropout=dropout,
            precision=precision,
            **path,
            **options,
        )

    full = make("full", **options)
    full.run(3, tasks.loader(shuffle=True), tasks.loader(23, 5))
    first = make("half", **options)
    first.run(1, tasks.loader(shuffle=True), tasks.loader(23, 5))
    resumed = make("half", seed=9, **options)
    resumed.load_checkpoint()
    resumed.run(2, tasks.loader(shuffle=True), tasks.loader(23, 5))
    assert tasks.outcome(resumed) == tasks.outcome(full)
    if precision == "fp32":
        one, two = make("one", devices[:1], 0.0), make("two", dropout=0.0, **options)
        one.run(2, tasks.loader(batch_size=8), tasks.loader(23, 5))
        two.run(2, tasks.loader(batch_size=4), tasks.loader(23, 5))
        assert tasks.outcome(two)["weights"] == pytest.approx(tasks.outcome(one)["weights"], abs=1e-4)


def test_workers_use_the_precision_of_the_method(tasks):
    by_argument, by_method, full = (tasks.make(PrecisionMixerAddon, precision=p) for p in ("bf16", "auto", "fp32"))
    by_method.set_precision("bf16")
    for trainer in (by_argument, by_method, full):
        trainer.run(1, tasks.loader())
    assert tasks.outcome(by_method)["weights"] == tasks.outcome(by_argument)["weights"]
    assert tasks.outcome(by_method)["weights"] != tasks.outcome(full)["weights"]


def test_only_one_process_writes_means_of_batches(tasks, capfd):
    trainer = tasks.make()
    trainer.set_log_every(2)
    trainer.run(1, tasks.loader())
    lines = [line for line in capfd.readouterr().err.splitlines() if " train 2/" in line]
    assert len(lines) == 1 and "loss: " in lines[0]


def test_mlflow_has_one_run_of_several_processes(tasks, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow", reason="Requires the mlflow extra.")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    trainer = tasks.make(MLflowLoggerAddon)
    trainer.set_mlflow(tracking_uri=uri)
    trainer.run(2, tasks.loader(), tasks.loader(23, 5))
    trainer.run(1, tasks.loader())
    client = mlflow.MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs(["0"])
    assert run.info.status == "FINISHED"
    assert [m.step for m in client.get_metric_history(run.info.run_id, "epoch/train_loss")] == [1, 2, 3]
