"""Use independent model, collator and metric components without Trainer."""
import torch
from zae_engine.data import CollateBase
from zae_engine.metrics import accuracy
from zae_engine.models import CNNBase
from zae_engine.nn_night import BasicBlock


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)

    collate = CollateBase(aux_key=(), functions=[lambda item: {**item, "x": item["x"] / 255}])
    samples = [{"x": torch.full((1, 32, 32), 255.0), "y": torch.tensor(i)} for i in range(2)]
    batch = collate(samples)
    assert batch["x"].shape == (2, 1, 32, 32)
    assert batch["x"].max().item() == 1.0

    model = CNNBase(block=BasicBlock, ch_in=1, ch_out=2, width=8, layers=[1, 1]).eval()
    with torch.no_grad():
        logits = model(batch["x"])
    assert logits.shape == (2, 2)
    score = accuracy(batch["y"], logits.argmax(dim=1))
    assert 0.0 <= float(score) <= 1.0
    print("Independent component example passed:", tuple(logits.shape), float(score))


if __name__ == "__main__":
    main()
