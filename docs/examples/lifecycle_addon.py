"""Stop training when validation stops improving, and report every committed epoch."""

from dataclasses import dataclass

import torch
from torch import nn

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import AddOnSpec, HookResult, LifecycleAddon


@dataclass(frozen=True)
class Best:
    epoch: int
    loss: float


class EarlyStop(LifecycleAddon):
    addon_spec = AddOnSpec("example.early_stop", provides={"best_epoch"})
    payload_type = Best

    def __init__(self, *, patience=2):
        self.patience = patience
        self.best = None

    def on_epoch_commit(self, trainer, context):
        loss = context.metrics["loss"]
        if self.best is None or loss < self.best.loss:
            self.best = Best(context.completed_epochs, loss)
            return HookResult(payload=self.best)
        if context.completed_epochs - self.best.epoch >= self.patience:
            return HookResult(stop=f"no improvement for {self.patience} epochs")


class Report(LifecycleAddon):
    addon_spec = AddOnSpec("example.report", requires={"best_epoch"}, after={"example.early_stop"})

    def on_epoch_commit(self, trainer, context):
        best = context.payload("example.early_stop", Best)
        print(f"epoch {context.completed_epochs}: loss {context.metrics['loss']:.2f}, best epoch {best.epoch}")

    def on_stop(self, trainer, context):
        print(f"stopped: {context.stop_reason}")


class Task(Trainer):
    def train_step(self, batch):
        x, y = batch
        return {"loss": nn.functional.mse_loss(self.model(x), y)}

    def test_step(self, batch):
        # A fixed validation curve keeps this example deterministic.
        curve = [1.0, 0.5, 0.6, 0.7, 0.4]
        return {"loss": torch.tensor(curve[self.progress_checker.completed_epochs])}


def main():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    trainer = Task.add_on(EarlyStop, Report)(
        model=model,
        device=torch.device("cpu"),
        mode="train",
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        log_bar=False,
        patience=2,
    )
    batch = (torch.randn(8, 2), torch.randn(8, 1))
    trainer.run(n_epoch=5, loader=[batch], valid_loader=[batch])
    assert trainer.progress_checker.completed_epochs == 4


if __name__ == "__main__":
    main()
