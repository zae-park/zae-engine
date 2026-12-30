import os.path
import shutil
from typing import Any, List

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

from zae_engine.data import CollateBase
from zae_engine.diffusion import DDPM, ForwardDiffusion, NoiseScheduler, TimestepEmbedding
from zae_engine.diffusion import DDPMTrainer as _DDPMTrainer
from zae_engine.schedulers import CosineAnnealingScheduler, WarmUpScheduler, SchedulerChain
from zae_engine.nn_night.blocks import UNetBlock


class CustomMNISTDataset(Dataset):
    """
    Custom Dataset class for MNIST data.

    This class wraps the torchvision MNIST dataset and returns a dictionary containing the image.

    Parameters
    ----------
    root : str
        Root directory of dataset where MNIST exists or will be saved.
    train : bool, optional
        If True, creates dataset from training set, otherwise from test set.
    transform : callable, optional
        A function/transform that takes in an image and returns a transformed version.
    download : bool, optional
        If True, downloads the dataset from the internet and puts it in root directory.
    """

    def __init__(self, root, train=True, transform=None, download=False):
        self.mnist = datasets.MNIST(root=root, train=train, transform=transform, download=download)

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        image, label = self.mnist[idx]
        return {"pixel_values": image}


class DDPMTrainer(_DDPMTrainer):
    """Trainer of `zae_engine.diffusion`, which also draws the samples and the training progress."""

    def visualize_samples(
        self,
        final_samples: torch.Tensor,
        intermediate_images: List[Any] = None,
        train_losses: List[float] = None,
        valid_losses: List[float] = None,
        lr_history: List[float] = None,
    ) -> None:
        """
        Visualize generated samples and training progress.

        Parameters
        ----------
        final_samples : torch.Tensor
            Final generated samples. Shape: (n_samples, channels, height, width).
        intermediate_images : List[Any], optional
            Intermediate images for selected samples. Shape: (num_selected, channels, height, width), by default None.
        train_losses : List[float], optional
            Training loss history, by default None.
        valid_losses : List[float], optional
            Validation loss history, by default None.
        lr_history : List[float], optional
            Learning rate history, by default None.
        """
        fig = plt.figure(figsize=(24, 18))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.2)

        # Upper Left (0:2, 0:2) - 2x2 grid region: 16 generated images with 4x4 grids
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        grid_img = make_grid(final_samples, nrow=4, padding=2, normalize=True)
        grid_img_np = grid_img.permute(1, 2, 0).cpu().numpy()
        ax1.imshow(grid_img_np)
        ax1.set_title("Generated Images (4x4 Grid)")
        ax1.axis("off")

        # Upper Right (0:2, 2:4) - 2x2 grid region: visualization of selected images using intermediate output
        if intermediate_images is not None and len(intermediate_images) > 0:
            # merge intermediate outputs to single grid
            intermediate_grids = []
            for img in intermediate_images:
                steps = torch.stack(img, dim=0)  # (steps, C, H, W)
                steps_grid = make_grid(steps, nrow=1, padding=2, normalize=True)
                intermediate_grids.append(steps_grid)

            # merge multiple grids to single image
            intermediate_grids = torch.stack(intermediate_grids, dim=0)  # (num_samples, C, H, W)
            intermediate_grids = make_grid(intermediate_grids, nrow=len(intermediate_grids), padding=1, normalize=True)
            intermediate_grids_np = intermediate_grids.permute(1, 2, 0).cpu().numpy()

            ax2 = fig.add_subplot(gs[0:2, 2:4])
            ax2.imshow(intermediate_grids_np)
            ax2.set_title("Intermediate Steps of Selected Images")
            ax2.axis("off")

        # Lower (2,0:4) : Line chart of train, valid loss & learning rate history
        ax3 = fig.add_subplot(gs[2, :])
        if train_losses is not None:
            ax3.plot(train_losses, label="Train Loss", color="blue")
        if valid_losses is not None:
            ax3.plot(valid_losses, label="Valid Loss", color="orange")
        if lr_history is not None:
            ax4 = ax3.twinx()  # 두 번째 y축 생성
            ax4.plot(lr_history, label="Learning Rate", color="green")
            ax4.set_ylabel("Learning Rate", color="green")
            ax4.tick_params(axis="y", labelcolor="green")
            ax4.legend(loc="upper right")
        ax3.set_title("Training and Validation Loss with Learning Rate")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.legend(loc="upper left")
        ax3.grid(True)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # config
    DDIM = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    epoch = 100
    learning_rate = 5e-3
    target_width = target_height = 64
    data_path = "./mnist_example"

    # NoiseScheduler & ForwardDiffusion
    noise_scheduler = NoiseScheduler()
    forward_diffusion = ForwardDiffusion(noise_scheduler=noise_scheduler)
    print("ForwardDiffusion initialized.")

    transform = transforms.Compose(
        [
            transforms.Resize((target_height, target_width)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    print("Transform defined.")

    dataset = CustomMNISTDataset(root=data_path, train=True, transform=transform, download=True)
    print("CustomMNISTDataset initialized.")

    collator = CollateBase(x_key=["pixel_values", "x_t", "x0", "t", "noise"], y_key=[], aux_key=[])
    collator.add_fn(name="forward_diffusion", fn=forward_diffusion)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collator.wrap())
    print("DataLoader initialized.")

    model = DDPM(
        block=UNetBlock, ch_in=1, ch_out=1, width=8, layers=[1, 1, 1, 1], skip_connect=True, timestep_embed_dim=256
    )
    print("Model defined.")

    # Optimizer & Scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    warm_up_steps = int(0.1 * len(train_loader) * epoch)
    scheduler = SchedulerChain(
        WarmUpScheduler(optimizer=optimizer, total_iters=warm_up_steps),
        CosineAnnealingScheduler(optimizer=optimizer, total_iters=len(train_loader) * epoch - warm_up_steps),
    )
    print("Optimizer and scheduler initialized.")

    # Trainer
    trainer = DDPMTrainer(
        model=model,
        device=device,
        mode="train",
        optimizer=optimizer,
        scheduler=scheduler,
        log_bar=True,
        scheduler_step_on_batch=True,
        gradient_clip=0.0,
    )
    trainer.noise_scheduling(noise_scheduler)
    print("Trainer initialized.")

    # 학습 수행
    print("Starting training...")
    trainer.run(n_epoch=epoch, loader=train_loader, valid_loader=None)
    trainer.save_model(os.path.join("../../ddpm_model.pth"))
    print("Training completed.")

    # 샘플 생성 및 시각화
    print("Generating samples...")
    trainer.toggle("test")
    generated = trainer.generate(
        n_samples=16,
        channels=1,
        height=target_height,
        width=target_width,
        intermediate=4,
        ddim=DDIM,
    )
    generated_samples, generated_intermediate_samples = generated
    # handling intermediate outputs
    generated_intermediate_samples = torch.stack([inter[:4] for inter in generated_intermediate_samples])
    trainer.visualize_samples(
        final_samples=generated_samples,
        intermediate_images=generated_intermediate_samples.permute(1, 0, 2, 3, 4),
        train_losses=trainer.get_loss_history("train"),
        valid_losses=None,
    )
    print("Sample generation and visualization completed.")
    shutil.rmtree(data_path)
