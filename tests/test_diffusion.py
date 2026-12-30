"""Diffusion with parts that can be exchanged. The example in tests/examples uses the same parts for images."""

import warnings

import pytest
import torch
from torch import nn

from zae_engine.diffusion import DDPM, DDPMTrainer, ForwardDiffusion, NoiseScheduler, sample
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night.blocks import UNetBlock


class Oracle(nn.Module):
    """Knows the data, and returns the noise that is in x_t."""

    def __init__(self, data, schedule):
        super().__init__()
        self.schedule, self.seen = schedule, []
        self.data = nn.Parameter(data)
        self.drop = nn.Dropout()

    def forward(self, x, t):
        assert x.device == t.device == self.data.device and not self.training and not torch.is_grad_enabled()
        self.seen.append(int(t[0]))
        shape = [-1] + [1] * (x.dim() - 1)
        a = self.schedule.sqrt_alpha_bar.to(t.device)[t].view(shape)
        s = self.schedule.sqrt_one_minus_alpha_bar.to(t.device)[t].view(shape)
        return (x - a * self.data) / s


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape", [(2, 1, 16), (2, 3, 4, 4), (2, 5)])
@pytest.mark.parametrize("ddim, steps", [(False, None), (True, None), (True, 10), (True, 7), (True, 1)])
def test_sampling_with_the_right_noise_returns_the_data(shape, ddim, steps, device):
    torch.manual_seed(0)
    schedule, data = NoiseScheduler(100, "linear", 1e-3, 0.1), torch.rand(shape) * 2 - 1
    model = Oracle(data, schedule).to(device)
    model.drop.eval()
    result, _ = sample(model, schedule, shape, ddim, steps)
    assert result.device.type == "cpu" and not result.requires_grad
    torch.testing.assert_close(result, data, atol=1e-3, rtol=0)
    assert model.training and not model.drop.training  # as before
    assert len(model.seen) == (steps or 100) and model.seen[0] == 99
    assert model.seen == sorted(set(model.seen), reverse=True)


def test_model_can_be_a_function_and_the_mode_returns_after_an_error():
    schedule = NoiseScheduler(8)
    result, saved = sample(lambda x, t: torch.zeros_like(x), schedule, (1, 2, 3), ddim=True, steps=4, intermediate=2)
    assert result.shape == (1, 2, 3) and len(saved) == 2
    model = nn.Bilinear(1, 1, 1)
    with pytest.raises(RuntimeError):
        sample(model, schedule, (2, 3))
    assert model.training


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"steps": 4}, "ddim=True"),
        ({"steps": 0, "ddim": True}, "from 1 to 8"),
        ({"steps": 9, "ddim": True}, "from 1 to 8"),
        ({"steps": 4, "ddim": True, "intermediate": 5}, "at most 4"),
    ],
)
def test_impossible_steps(arguments, message):
    with pytest.raises(ValueError, match=message):
        sample(lambda x, t: x, NoiseScheduler(8), (1, 1, 4), **arguments)


@pytest.mark.parametrize("shape", [(3,), (1, 12), (3, 4, 4), (1, 2, 3, 4)])
def test_noised_data_of_any_shape(shape):
    schedule = NoiseScheduler(10)
    data = torch.rand(shape)
    out = ForwardDiffusion(schedule, key="signal")({"signal": data})
    t = out["t"]
    assert out["x_t"].shape == shape and t.shape == (1,)
    expected = schedule.sqrt_alpha_bar[t] * data + schedule.sqrt_one_minus_alpha_bar[t] * out["noise"]
    torch.testing.assert_close(out["x_t"], expected)
    with pytest.raises(KeyError, match="signal"):
        ForwardDiffusion(schedule, key="signal")({"pixel_values": data})


@pytest.mark.parametrize("device", devices)
def test_sigma_on_the_device_of_the_timesteps(device):
    schedule = NoiseScheduler(5)
    t = torch.arange(5, device=device)
    for ddim in (False, True):
        sigma = schedule.get_sigma(t, ddim=ddim)
        assert sigma.device == t.device and sigma.shape == (5,)


@pytest.mark.parametrize("device", devices)
def test_converted_model_trains_and_generates_signals(device):
    torch.manual_seed(0)
    schedule = NoiseScheduler(10)
    model = DimConverter(DDPM(UNetBlock, 1, 1, 8, [1, 1], skip_connect=True, timestep_embed_dim=16)).convert("2d -> 1d")
    noise = ForwardDiffusion(schedule)
    samples = [noise({"pixel_values": torch.zeros(1, 16)}) for _ in range(8)]
    batch = {k: torch.stack([s[k] for s in samples]) for k in ("x_t", "t", "noise")}
    optimizer = torch.optim.Adam(model.parameters(), 0.01)
    trainer = DDPMTrainer(model, torch.device(device), "train", optimizer, None, log_bar=False)
    trainer.noise_scheduling(schedule)
    trainer.run(n_epoch=30, loader=[batch])
    history = [float(loss) for loss in trainer.get_loss_history("train")]
    assert history[-1] < 0.5 * history[0]
    torch.manual_seed(1)
    result, saved = trainer.generate(2, 1, 16, ddim=True, steps=5, intermediate=5)
    assert result.shape == (2, 1, 16) and result.isfinite().all() and len(saved) == 5
    torch.manual_seed(1)
    torch.testing.assert_close(sample(model, schedule, (2, 1, 16), ddim=True, steps=5)[0], result)


def test_old_names_are_the_same_classes():
    pytest.importorskip("matplotlib")
    from zae_engine.examples import ddpm_mnist

    for name in ("NoiseScheduler", "ForwardDiffusion", "TimestepEmbedding", "DDPM"):
        assert getattr(ddpm_mnist, name).__module__ == "zae_engine.diffusion"
    assert issubclass(ddpm_mnist.DDPMTrainer, DDPMTrainer)


class Underestimate(torch.nn.Module):
    """Finds slightly too little noise, as trained models do."""

    def forward(self, x, t):
        return 0.95 * x


class Exaggeration(torch.nn.Module):
    """Finds too much noise, which adds up over many steps."""

    def forward(self, x, t):
        return 1.05 * x


def test_clip_keeps_many_steps_stable():
    result, _ = sample(Exaggeration(), NoiseScheduler(1000, "cosine"), (4, 1, 8), ddim=True, clip=1.0)
    assert result.abs().max() < 1.2


def test_clip_keeps_errors_of_the_model_small():
    torch.manual_seed(0)
    model, schedule, shape = Underestimate(), NoiseScheduler(1000, "cosine"), (8, 1, 16)
    with pytest.warns(UserWarning, match="Set clip"):
        result, _ = sample(model, schedule, shape, ddim=True, steps=10)
    assert result.abs().max() > 10
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for arguments in ({"ddim": True, "steps": 10}, {"ddim": True, "steps": 1}, {"ddim": True}, {}):
            result, _ = sample(model, schedule, shape, clip=1.0, **arguments)
            assert result.abs().max() < 1.2
        sample(model, schedule, shape, ddim=True)  # all timesteps
        sample(model, NoiseScheduler(1000), shape, ddim=True, steps=10)
        sample(model, schedule, shape, ddim=True, steps=1)
    with pytest.raises(ValueError, match="positive"):
        sample(model, schedule, shape, clip=0)


@pytest.mark.parametrize("ddim", [False, True])
def test_clip_changes_nothing_within_the_limit(ddim):
    schedule, data = NoiseScheduler(50, "linear", 1e-3, 0.1), torch.rand(2, 1, 8)
    model = Oracle(data, schedule).eval()
    results = []
    for clip in (None, 10.0):
        torch.manual_seed(0)
        results.append(sample(model, schedule, data.shape, ddim, clip=clip)[0])
    torch.testing.assert_close(*results, atol=1e-4, rtol=0)
