"""Pretrain an encoder without labels, then pass its knowledge to a smaller model."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from zae_engine.data import CollateBase
from zae_engine.loss import distillation, nt_xent
from zae_engine.metrics import accuracy
from zae_engine.models import CNNBase
from zae_engine.models.converter import DimConverter
from zae_engine.nn_night import BasicBlock
from zae_engine.trainer import Trainer


def cnn(outputs, width):
    return DimConverter(CNNBase(BasicBlock, 1, outputs, width, [1, 1])).convert("2d -> 1d")


def waves(count):
    """Noisy signals of 4 frequencies, each with a random phase."""
    labels = torch.arange(count) % 4
    phase = 2 * torch.pi * torch.rand(count, 1)
    signals = torch.sin(2 * torch.pi * (3 + 2 * labels[:, None]) * torch.arange(64) / 64 + phase)
    return (signals + 0.5 * torch.randn(count, 64)).unsqueeze(1), labels


def augment(signal):
    """A change that keeps the class: another start, volume and noise."""
    shifted = signal.roll(int(torch.randint(64, ())), dims=-1)
    return shifted * (0.5 + torch.rand(())) + 0.5 * torch.randn_like(signal)


def two_views(sample):
    return {"first": augment(sample["x"]), "second": augment(sample["x"])}


class Contrastive(Trainer):
    def train_step(self, batch):
        return {"loss": nt_xent(self.model(batch["first"]), self.model(batch["second"]), temperature=0.2)}

    test_step = train_step


class Distillation(Trainer):
    teacher = None

    def train_step(self, batch):
        with torch.no_grad():
            target = self.teacher(batch)
        return {"loss": distillation(self.model(batch), target)}

    test_step = train_step


def trainer_of(kind, model):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    return kind(model, torch.device("cpu"), "train", optimizer, None, log_bar=False)


def with_classifier(encoder, signals, labels):
    """Freeze the encoder and fit one linear layer on its output."""
    encoder.eval().requires_grad_(False)
    head = nn.Linear(16, 4)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(100):
        optimizer.zero_grad()
        F.cross_entropy(head(encoder(signals)), labels).backward()
        optimizer.step()
    return nn.Sequential(encoder, head).eval()


def main():
    torch.manual_seed(5)
    torch.set_num_threads(1)
    signals, _ = waves(256)  # without labels
    few_signals, few_labels = waves(8)
    test_signals, test_labels = waves(200)

    # 1. The encoder learns to recognize two changed versions of the same signal.
    encoder = cnn(outputs=16, width=16)
    collate = CollateBase(x_key=["first", "second"], y_key=[], aux_key=[], functions=[two_views])
    loader = DataLoader([{"x": s} for s in signals], batch_size=64, shuffle=True, collate_fn=collate)
    trainer_of(Contrastive, encoder).run(n_epoch=20, loader=loader)

    # 2. A linear layer learns from 8 labels, on this encoder and on a random one.
    teacher = with_classifier(encoder, few_signals, few_labels)
    random = with_classifier(cnn(outputs=16, width=16), few_signals, few_labels)

    # 3. A smaller model learns the outputs of the teacher, again without labels.
    student = cnn(outputs=4, width=8)
    trainer = trainer_of(Distillation, student)
    trainer.teacher = teacher
    trainer.run(n_epoch=20, loader=DataLoader(signals, batch_size=16, shuffle=True))
    student.eval()

    scores, sizes = {}, {}
    for name, model in {"random encoder": random, "teacher": teacher, "student": student}.items():
        with torch.no_grad():
            scores[name] = round(float(accuracy(test_labels, model(test_signals).argmax(1))), 3)
        sizes[name] = sum(p.numel() for p in model.parameters())
    assert scores["teacher"] > scores["random encoder"] + 0.1
    assert scores["student"] > 0.8 and sizes["student"] < sizes["teacher"] / 3
    print("accuracy", scores, "parameters", sizes)


if __name__ == "__main__":
    main()
