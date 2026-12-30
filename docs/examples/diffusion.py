"""Train two different models with the same diffusion method, on signals."""
import torch
from torch import nn
from torch.utils.data import DataLoader
from zae_engine.data import CollateBase
from zae_engine.diffusion import DDPM, DDPMTrainer, ForwardDiffusion, NoiseScheduler, TimestepEmbedding, sample
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night.blocks import UNetBlock


class SmallDenoiser(nn.Module):
    """Any model works that takes the noised data and the timesteps, and returns the noise."""

    def __init__(self, width=64):
        super().__init__()
        self.time = TimestepEmbedding(width)
        self.first = nn.Conv1d(1, width, 9, padding=4)
        self.last = nn.Sequential(
            nn.SiLU(), nn.Conv1d(width, width, 9, padding=12, dilation=3), nn.SiLU(), nn.Conv1d(width, 1, 1)
        )

    def forward(self, x, t):
        return self.last(self.first(x) + self.time(t)[:, :, None])


def main():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    # Waves with a random phase. Every value is between -1 and 1.
    phase = 2 * torch.pi * torch.rand(256, 1)
    signals = torch.sin(4 * torch.pi * torch.arange(32) / 32 + phase).unsqueeze(1)

    schedule = NoiseScheduler(timesteps=100, beta_start=1e-3, beta_end=0.1)
    collate = CollateBase(x_key=["x_t", "t", "noise"], y_key=[], aux_key=[])
    collate.add_fn("noise", ForwardDiffusion(schedule, key="signal"))
    loader = DataLoader([{"signal": s} for s in signals], batch_size=32, shuffle=True, collate_fn=collate)

    unet = DDPM(UNetBlock, 1, 1, width=8, layers=[1, 1], skip_connect=True, timestep_embed_dim=32)
    for model in (DimConverter(unet).convert("2d -> 1d"), SmallDenoiser()):
        trainer = DDPMTrainer(
            model, torch.device("cpu"), "train", torch.optim.Adam(model.parameters(), lr=3e-3), None, log_bar=False
        )
        trainer.run(n_epoch=40, loader=loader)
        history = torch.stack(trainer.get_loss_history("train"))
        assert history[-8:].mean() < 0.5 * history[:8].mean()

        # 10 steps of DDIM instead of the 100 steps of the training.
        result, _ = sample(model, schedule, shape=(16, 1, 32), ddim=True, steps=10)
        assert result.shape == (16, 1, 32) and result.isfinite().all()
        # Most of the energy of the data is in one frequency, unlike that of noise.
        energy = torch.fft.rfft(result, dim=-1).abs().square().mean(dim=(0, 1))
        share = float(energy[2] / energy.sum())
        assert share > 0.5
        print(type(model).__name__, "loss", round(float(history[-8:].mean()), 3), "share of the wave", round(share, 2))


if __name__ == "__main__":
    main()
