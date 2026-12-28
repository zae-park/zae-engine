"""DDPM example with synthetic images, without a download."""

import pytest
import torch

pytest.importorskip("matplotlib").use("Agg")

from torch.utils.data import DataLoader

from zae_engine.data import CollateBase
from zae_engine.examples.ddpm_mnist import DDPM, DDPMTrainer, ForwardDiffusion, NoiseScheduler
from zae_engine.nn_night.blocks import Bottleneck, UNetBlock


def trainer_of(model, schedule):
    trainer = DDPMTrainer(model=model, device=torch.device("cpu"), mode="train", optimizer=None, scheduler=None)
    trainer.noise_scheduling(schedule)
    return trainer


class Oracle(torch.nn.Module):
    """Knows the image, and returns the noise that is in x_t."""

    def __init__(self, image, schedule):
        super().__init__()
        self.image, self.schedule = image, schedule
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        a, s = (v[t].view(-1, 1, 1, 1) for v in (self.schedule.sqrt_alpha_bar, self.schedule.sqrt_one_minus_alpha_bar))
        return (x - a * self.image) / s


class FixedNoise(torch.nn.Module):
    """Predicts the noise that DDIM started from."""

    def __init__(self, image, schedule):
        super().__init__()
        self.image, self.schedule, self.noise = image, schedule, None
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        if self.noise is None:
            self.noise = Oracle(self.image, self.schedule)(x, t)
        return self.noise


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_schedule_covers_all_timesteps(kind):
    schedule = NoiseScheduler(50, kind)
    assert schedule.beta.shape == schedule.alpha_bar.shape == (50,)
    assert (schedule.alpha_bar.diff() < 0).all()
    sigma = schedule.get_sigma(torch.arange(50))
    assert sigma[0] == 0
    torch.testing.assert_close(sigma[1:] ** 2, schedule.posterior_variance)


@pytest.mark.parametrize("ddim, model", [(False, Oracle), (True, Oracle), (True, FixedNoise)])
def test_sampling_with_the_right_noise_returns_the_image(ddim, model):
    torch.manual_seed(0)
    schedule, image = NoiseScheduler(200), torch.rand(2, 1, 4, 4) * 2 - 1
    trainer = trainer_of(model(image, schedule), schedule)
    result, steps = trainer.generate(2, 1, 4, 4, intermediate=4, ddim=ddim)
    torch.testing.assert_close(result, image, atol=1e-3, rtol=0)
    assert len(steps) == 4


@pytest.mark.parametrize("block, layers", [(UNetBlock, [1, 1, 1]), (UNetBlock, [1, 1, 1, 1]), (Bottleneck, [1, 1])])
def test_prediction_is_not_limited(block, layers):
    model = DDPM(block, 1, 1, 8, layers, skip_connect=True, timestep_embed_dim=16)
    with torch.no_grad():
        model.fc.bias.fill_(-3)
    out = model(torch.randn(2, 1, 16, 16), torch.tensor([1, 2]))
    assert out.shape == (2, 1, 16, 16)
    assert out.min() < 0


def test_training_on_collated_batches():
    torch.manual_seed(0)
    schedule = NoiseScheduler(20)
    collate = CollateBase(x_key=["pixel_values", "x_t", "x0", "t", "noise"], y_key=[], aux_key=[])
    collate.add_fn("forward_diffusion", ForwardDiffusion(schedule))
    images = [{"pixel_values": torch.zeros(1, 16, 16)} for _ in range(32)]
    loader = DataLoader(images, 8, collate_fn=collate.wrap())
    model = DDPM(UNetBlock, 1, 1, 8, [1, 1], skip_connect=True, timestep_embed_dim=16)
    trainer = trainer_of(model, schedule)
    trainer.optimizer = torch.optim.Adam(model.parameters(), 0.01)
    trainer.run(n_epoch=15, loader=loader)
    history = [float(loss) for loss in trainer.get_loss_history("train")]
    assert len(history) == 60  # losses only, not the outputs
    assert sum(history[-4:]) < 0.5 * sum(history[:4])
    assert trainer.generate(2, 1, 16, 16)[0].isfinite().all()


@pytest.mark.parametrize("intermediate", [0, 1, 3, 4, 7, 8])
def test_number_of_intermediate_samples(intermediate):
    class Zero(torch.nn.Linear):
        def forward(self, x, t):
            return torch.zeros_like(x)

    trainer = trainer_of(Zero(1, 1), NoiseScheduler(timesteps=8))
    assert len(trainer.generate(1, 1, 4, 4, intermediate=intermediate)[1]) == intermediate
    with pytest.raises(ValueError, match="between 0 and 8"):
        trainer.generate(1, 1, 4, 4, intermediate=9)
