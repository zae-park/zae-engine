"""Train a tiny classifier using the public Trainer contract."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from zae_engine.trainer import Trainer


class Classifier(Trainer):
    def train_step(self, batch):
        x, target = batch
        logits = self.model(x)
        return {"loss": nn.functional.cross_entropy(logits, target), "output": logits.detach()}

    def test_step(self, batch):
        return self.train_step(batch)


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x = torch.randn(32, 4)
    y = (x.sum(dim=1) > 0).long()
    train = DataLoader(TensorDataset(x[:24], y[:24]), batch_size=8)
    valid = DataLoader(TensorDataset(x[24:], y[24:]), batch_size=8)

    model = nn.Linear(4, 2)
    trainer = Classifier(
        model=model,
        device=torch.device("cpu"),
        mode="train",
        optimizer=torch.optim.Adam(model.parameters(), lr=0.05),
        scheduler=None,
        log_bar=False,
    )
    before = model.weight.detach().clone()
    trainer.run(n_epoch=2, loader=train, valid_loader=valid)
    assert trainer.progress_checker.completed_epochs == 2
    assert trainer.progress_checker.optimizer_updates == 6
    assert not torch.equal(before, model.weight)
    print("Training example passed: 2 epochs, 6 optimizer updates.")


if __name__ == "__main__":
    main()
