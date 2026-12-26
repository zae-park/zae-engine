"""Adapt a 2D CNN to a length-based signal classification experiment."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from zae_engine.metrics import accuracy
from zae_engine.models import CNNBase
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night import BasicBlock
from zae_engine.trainer import Trainer


class SignalClassifier(Trainer):
    def train_step(self, batch):
        signals, labels = batch
        logits = self.model(signals)
        return {"loss": nn.functional.cross_entropy(logits, labels), "output": logits.detach()}

    def test_step(self, batch):
        return self.train_step(batch)


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    labels = torch.arange(24) % 2
    time = torch.arange(128) / 128
    signals = torch.sin(2 * torch.pi * (3 + 4 * labels[:, None]) * time)
    signals = (signals + 0.1 * torch.randn_like(signals)).unsqueeze(1)
    assert signals.shape == (24, 1, 128)

    source = CNNBase(block=BasicBlock, ch_in=1, ch_out=2, width=8, layers=[1, 1])
    model = DimConverter(source).convert("2d -> 1d")
    assert isinstance(model.body[0][0].conv1, nn.Conv1d)
    assert isinstance(source.body[0][0].conv1, nn.Conv2d)
    # Converted layers are initialized afresh; train this model from scratch.
    trainer = SignalClassifier(
        model=model, device=torch.device("cpu"), mode="train",
        optimizer=torch.optim.Adam(model.parameters(), lr=0.01), scheduler=None, log_bar=False,
    )
    before = model.body[0][0].conv1.weight.detach().clone()
    train = DataLoader(TensorDataset(signals[:16], labels[:16]), batch_size=4)
    valid = DataLoader(TensorDataset(signals[16:], labels[16:]), batch_size=4)
    trainer.run(n_epoch=2, loader=train, valid_loader=valid)
    model.eval()
    with torch.no_grad():
        logits = model(signals[16:])
    score = accuracy(labels[16:], logits.argmax(1))
    assert logits.shape == (8, 2) and logits.isfinite().all()
    assert 0.0 <= float(score) <= 1.0
    assert trainer.progress_checker.optimizer_updates == 8
    assert not torch.equal(before, model.body[0][0].conv1.weight)
    print("Signal classification passed:", tuple(logits.shape), "accuracy", float(score))


if __name__ == "__main__":
    main()
