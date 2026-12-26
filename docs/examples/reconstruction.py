"""Denoise synthetic images using paired corrupted and clean inputs."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from zae_engine.metrics import mse
from zae_engine.models import AutoEncoder
from zae_engine.nn_night.blocks import UNetBlock
from zae_engine.trainer import Trainer


class Reconstructor(Trainer):
    def train_step(self, batch):
        noisy, clean = batch
        restored = self.model(noisy)
        return {"loss": nn.functional.mse_loss(restored, clean), "output": restored.detach()}

    def test_step(self, batch):
        return self.train_step(batch)


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    axis = torch.linspace(0, 1, 32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    phase = torch.linspace(0, torch.pi, 8)[:, None, None]
    clean = ((torch.sin(2 * torch.pi * (xx + yy) + phase) + 1) / 2).unsqueeze(1)
    noisy = (clean + 0.2 * torch.randn_like(clean)).clamp(0, 1)
    model = AutoEncoder(
        block=UNetBlock, ch_in=1, ch_out=1, width=4, layers=[1, 1, 1, 1], skip_connect=False,
    )
    trainer = Reconstructor(
        model=model, device=torch.device("cpu"), mode="train",
        optimizer=torch.optim.Adam(model.parameters(), lr=0.005), scheduler=None, log_bar=False,
    )
    before = model.fc.weight.detach().clone()
    train = DataLoader(TensorDataset(noisy[:6], clean[:6]), batch_size=2)
    valid = DataLoader(TensorDataset(noisy[6:], clean[6:]), batch_size=2)
    trainer.run(n_epoch=2, loader=train, valid_loader=valid)
    model.eval()
    with torch.no_grad():
        restored = model(noisy[6:])
    assert restored.shape == clean[6:].shape == (2, 1, 32, 32)
    assert restored.isfinite().all() and (restored >= 0).all() and (restored <= 1).all()
    input_error, output_error = mse(noisy[6:], clean[6:]), mse(restored, clean[6:])
    assert 0 <= input_error <= 1 and 0 <= output_error <= 1
    assert trainer.progress_checker.optimizer_updates == 6
    assert not torch.equal(before, model.fc.weight)
    print("Reconstruction passed: input/output MSE", input_error, output_error)


if __name__ == "__main__":
    main()
