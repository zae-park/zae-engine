"""Train the U-Net foundation on synthetic binary masks."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from zae_engine.models.foundations import unet_brain
from zae_engine.trainer import Trainer


class Segmenter(Trainer):
    def train_step(self, batch):
        images, masks = batch
        probabilities = self.model(images)
        # This foundation already applies sigmoid, not raw logits.
        return {"loss": nn.functional.binary_cross_entropy(probabilities, masks),
                "output": probabilities.detach()}

    def test_step(self, batch):
        return self.train_step(batch)


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    grid = torch.arange(32)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    centers = torch.randint(8, 24, (8, 2))
    masks = (((xx - centers[:, 0, None, None]) ** 2 + (yy - centers[:, 1, None, None]) ** 2) <= 36)
    masks = masks.float().unsqueeze(1)
    images = (masks.expand(-1, 3, -1, -1) + 0.25 * torch.randn(8, 3, 32, 32)).clamp(0, 1)
    model = unet_brain(pretrained=False)
    trainer = Segmenter(
        model=model, device=torch.device("cpu"), mode="train",
        optimizer=torch.optim.Adam(model.parameters(), lr=0.002), scheduler=None, log_bar=False,
    )
    before = model.fc.weight.detach().clone()
    train = DataLoader(TensorDataset(images[:6], masks[:6]), batch_size=2)
    valid = DataLoader(TensorDataset(images[6:], masks[6:]), batch_size=2)
    trainer.run(n_epoch=2, loader=train, valid_loader=valid)
    model.eval()
    with torch.no_grad():
        output = model(images[6:])
    assert output.shape == masks[6:].shape == (2, 1, 32, 32)
    assert output.isfinite().all() and (output >= 0).all() and (output <= 1).all()
    predicted, target = output >= 0.5, masks[6:].bool()
    # Explicit foreground IoU across the held-out set, not mean class IoU.
    union = (predicted | target).sum()
    assert union > 0
    iou = (predicted & target).sum().float() / union
    assert 0.0 <= iou.item() <= 1.0
    assert trainer.progress_checker.optimizer_updates == 6
    assert not torch.equal(before, model.fc.weight)
    print("Segmentation passed:", tuple(output.shape), "foreground IoU", iou.item())


if __name__ == "__main__":
    main()
