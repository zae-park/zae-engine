"""Combine built-in add-ons: train, stop early, and continue from the last saved epoch."""

import tempfile

import torch
from torch import nn

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import PrecisionMixerAddon, SignalHandlerAddon, StateManagerAddon

TOTAL_EPOCHS = 4


class Task(Trainer):
    def train_step(self, batch):
        x, y = batch
        return {"loss": nn.functional.mse_loss(self.model(x), y)}

    test_step = train_step


def build(save_path):
    model = nn.Linear(2, 1)
    # Add MLflowLoggerAddon and mlflow={"experiment_name": ...} to log the run to MLflow.
    return Task.add_on(PrecisionMixerAddon, StateManagerAddon, SignalHandlerAddon)(
        model=model,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        mode="train",
        optimizer=torch.optim.AdamW(model.parameters(), lr=0.01),
        log_bar=False,
        precision="auto",
        save_path=save_path,
        checkpoint_every=1,
    )


def main():
    torch.manual_seed(0)
    batches = [(torch.randn(8, 2), torch.randn(8, 1)) for _ in range(3)]
    with tempfile.TemporaryDirectory() as save_path:
        trainer = build(save_path)
        trainer.run(2, batches)  # stands for a run that was stopped, for example with Ctrl+C

        trainer = build(save_path)
        trainer.load_checkpoint()
        done = trainer.progress_checker.completed_epochs
        print(f"continue after epoch {done}")
        trainer.run(TOTAL_EPOCHS - done, batches)
        assert trainer.stop_reason is None and trainer.progress_checker.completed_epochs == TOTAL_EPOCHS


if __name__ == "__main__":
    main()
