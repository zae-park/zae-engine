"""Diffusion with separate parts: noise schedule, noised batches, model, training and sampling."""

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn
from torch import Tensor

from zae_engine.models import AutoEncoder
from zae_engine.models.builds.cnn import expansion_of
from zae_engine.nn_night.blocks import UNetBlock
from zae_engine.trainer import Trainer

__all__ = ["NoiseScheduler", "ForwardDiffusion", "sample", "TimestepEmbedding", "DDPM", "DDPMTrainer"]


class NoiseScheduler:
    """
    Scheduler for managing the noise levels in DDPM.

    This class defines the noise schedule used in the diffusion process, supporting both linear and cosine schedules.

    Parameters
    ----------
    timesteps : int, optional
        Total number of diffusion steps. Default is 1000.
    schedule : str, optional
        Type of noise schedule ('linear', 'cosine'). Default is 'linear'.
    beta_start : float, optional
        Starting value of beta. Default is 1e-4.
    beta_end : float, optional
        Ending value of beta. Default is 0.02.

    Attributes
    ----------
    beta : torch.Tensor
        Noise levels for each timestep.
    alpha : torch.Tensor
        1 - beta for each timestep.
    alpha_bar : torch.Tensor
        Cumulative product of alpha up to each timestep.
    sqrt_alpha_bar : torch.Tensor
        Square root of alpha_bar.
    sqrt_one_minus_alpha_bar : torch.Tensor
        Square root of (1 - alpha_bar).
    posterior_variance : torch.Tensor
        Variance used in the posterior distribution, for the timesteps from 1. It has timesteps - 1 entries.
    timesteps : int
        Total number of diffusion steps.

    Examples
    --------
    >>> from zae_engine.diffusion import NoiseScheduler
    >>> schedule = NoiseScheduler(timesteps=1000, schedule="linear")
    >>> round(schedule.alpha_bar[0].item(), 4), round(schedule.alpha_bar[-1].item(), 4)
    (0.9999, 0.0)
    """

    def __init__(self, timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02):
        self.timesteps = timesteps

        if schedule == "linear":
            self.beta = self.linear_beta_schedule(timesteps, beta_start, beta_end)
        elif schedule == "cosine":
            self.beta = self.cosine_beta_schedule(timesteps)
        else:
            raise NotImplementedError(f"Schedule '{schedule}' is not implemented.")

        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

        # Precompute terms for efficiency
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1 - self.alpha_bar)
        self.posterior_variance = self.beta[1:] * (1 - self.alpha_bar[:-1]) / (1 - self.alpha_bar[1:])

    def linear_beta_schedule(self, timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
        """
        Linear schedule for beta.

        Parameters
        ----------
        timesteps : int
            Total number of diffusion steps.
        beta_start : float
            Starting value of beta.
        beta_end : float
            Ending value of beta.

        Returns
        -------
        torch.Tensor
            Beta schedule.
        """
        return torch.linspace(beta_start, beta_end, timesteps)

    def cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine schedule for beta as proposed in https://arxiv.org/abs/2102.09672.

        Parameters
        ----------
        timesteps : int
            Total number of diffusion steps.
        s : float, optional
            Small offset to prevent beta from being exactly 0. Default is 0.008.

        Returns
        -------
        torch.Tensor
            Beta schedule.
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, min=1e-4, max=0.999)
        return betas

    def get_sigma(self, t: torch.Tensor, ddim: bool = False) -> torch.Tensor:
        """
        Get the sigma value for a given timestep. It is 0 for the last denoising step, t = 0.

        Parameters
        ----------
        t : torch.Tensor
            Timestep tensor.
        ddim : bool, optional
            Whether to use DDIM sampling. If True, uses sigma=0 for deterministic sampling.

        Returns
        -------
        torch.Tensor
            Sigma value for the given timestep.
        """
        if ddim:
            return torch.zeros_like(self.beta[t.cpu()]).to(t.device)  # Deterministic sampling for DDIM
        else:
            # posterior_variance starts at t = 1.
            return torch.sqrt(torch.cat((torch.zeros(1), self.posterior_variance))[t.cpu()]).to(t.device)


class ForwardDiffusion:
    """
    Class for performing the forward diffusion process by adding noise to the input data.

    This class adds noise to the input data at a randomly sampled timestep, producing the noised data `x_t`,
    along with the original data `x0`, the timestep `t`, and the noise added.

    Parameters
    ----------
    noise_scheduler : NoiseScheduler
        Instance of NoiseScheduler managing the noise levels.
    key : str, optional
        Key of the original data in the batch. Default is 'pixel_values'.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.diffusion import ForwardDiffusion, NoiseScheduler
    >>> diffuse = ForwardDiffusion(NoiseScheduler(1000), key="signal")
    >>> sample = diffuse({"signal": torch.randn(1, 64)})
    >>> sorted(sample)
    ['noise', 'signal', 't', 'x0', 'x_t']
    >>> sample["x_t"].shape
    torch.Size([1, 64])
    """

    def __init__(self, noise_scheduler: NoiseScheduler, key: str = "pixel_values"):
        self.noise_scheduler = noise_scheduler
        self.key = key

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Applies forward diffusion by adding noise to the input data at a random timestep.

        Parameters
        ----------
        batch : Dict[str, Any]
            One sample, with data of any shape under `key`. Use this object as a function of a collator.

        Returns
        -------
        Dict[str, Any]
            The batch with added noise, original data, and timestep information.
            Contains:
                - 'x_t': Noised data.
                - 'x0': Original data.
                - 't': Timestep.
                - 'noise': Added noise.
        """
        key = self.key
        if key not in batch:
            raise KeyError(f"Batch must contain '{key}' key.")

        origin = batch[key]

        # Sample random timestep
        t = torch.randint(0, self.noise_scheduler.timesteps, (1,)).long()

        noise = torch.randn_like(origin)

        # Calculate x_t
        sqrt_alpha_bar_t = self.noise_scheduler.sqrt_alpha_bar[t]
        sqrt_one_minus_alpha_bar_t = self.noise_scheduler.sqrt_one_minus_alpha_bar[t]
        x_t = sqrt_alpha_bar_t * origin + sqrt_one_minus_alpha_bar_t * noise

        batch["x_t"] = x_t
        batch["x0"] = origin
        batch["t"] = t
        batch["noise"] = noise

        return batch


def sample(
    model: Callable[[Tensor, Tensor], Tensor],
    noise_scheduler: NoiseScheduler,
    shape: Sequence[int],
    ddim: bool = False,
    steps: Optional[int] = None,
    intermediate: int = 0,
    clip: Optional[float] = None,
) -> Tuple[Tensor, List[Tensor]]:
    """
    Generate samples from noise with DDPM or DDIM, without a gradient.

    The noise comes from the CPU, so that a seed gives the same noise on every device.

    Parameters
    ----------
    model : Callable
        Takes noised data of `shape` and timesteps of shape (shape[0],), and returns the predicted noise. A module
        gets them on the device of its parameters, and runs in evaluation mode.
    noise_scheduler : NoiseScheduler
        The schedule of the training.
    shape : Sequence[int]
        Shape of the result, with the number of samples first: (n, channels, length) or (n, channels, height, width).
    ddim : bool, optional
        If True, uses the deterministic update of DDIM [1]_, otherwise DDPM [2]_. Default is False.
    steps : int, optional
        Number of denoising steps, evenly spaced over the timesteps. Fewer steps are faster, and need `ddim=True`.
        By default all timesteps.
    intermediate : int, optional
        Number of evenly spaced intermediate samples to save, at most the number of steps. Default is 0.
    clip : float, optional
        Keep the data that is estimated in every step between ``-clip`` and ``clip``. Use the largest absolute value
        of the training data, such as 1.0 for data between -1 and 1. The cosine schedule needs it with few steps,
        because it starts so close to pure noise that small errors of the model grow without limit. By default the
        data is not limited, and a warning tells if this is a problem.

    Returns
    -------
    Tuple[Tensor, List[Tensor]]
        Samples of `shape` and the intermediate samples, both on the CPU.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.diffusion import NoiseScheduler, sample
    >>> model = torch.nn.Conv1d(1, 1, 3, padding=1)  # any network that finds the noise of x at the timesteps t
    >>> result, saved = sample(lambda x, t: model(x), NoiseScheduler(1000), (2, 1, 64), ddim=True, steps=10, intermediate=2)
    >>> result.shape, len(saved)
    (torch.Size([2, 1, 64]), 2)

    References
    ----------
    .. [1] Song, Jiaming, et al. "Denoising Diffusion Implicit Models." ICLR 2021. https://arxiv.org/abs/2010.02502
    .. [2] Ho, Jonathan, et al. "Denoising Diffusion Probabilistic Models." NeurIPS 2020.
           https://arxiv.org/abs/2006.11239
    """
    timesteps = noise_scheduler.timesteps
    steps = timesteps if steps is None else steps
    if not 1 <= steps <= timesteps:
        raise ValueError(f"steps must be from 1 to {timesteps}, but received {steps}.")
    if steps < timesteps and not ddim:
        raise ValueError("Fewer steps than timesteps need ddim=True.")
    if intermediate > steps:
        raise ValueError(f"intermediate must be at most {steps}, but received {intermediate}.")
    if clip is not None and clip <= 0:
        raise ValueError(f"clip must be positive, but received {clip}.")
    beta, alpha, alpha_bar = noise_scheduler.beta, noise_scheduler.alpha, noise_scheduler.alpha_bar
    sigma, posterior_variance = noise_scheduler.sqrt_one_minus_alpha_bar, noise_scheduler.posterior_variance

    # Ends at the last timestep, where the training data is noise.
    visited = [timesteps * (i + 1) // steps - 1 for i in range(steps)]
    save_steps = {steps * (i + 1) // intermediate - 1 for i in range(intermediate)}
    if ddim and clip is None and steps > 1:
        # How much of an error of the first prediction remains after the first step.
        growth = float(torch.sqrt(alpha_bar[visited[-2]] / alpha_bar[visited[-1]]))
        if growth > 100:
            warnings.warn(
                f"The first of {steps} steps enlarges errors of the model {growth:.0f} times, so the samples may be far "
                "outside the range of the data. Set clip to the largest absolute value of the data, or use more steps."
            )
    module = model if isinstance(model, nn.Module) else None
    parameter = next(module.parameters(), None) if module else None
    device = torch.device("cpu") if parameter is None else parameter.device
    modes = [(m, m.training) for m in module.modules()] if module else []

    x, saved = torch.randn(*shape), []
    try:
        if module:
            module.eval()
        for i in reversed(range(steps)):
            t = visited[i]
            with torch.no_grad():
                predict = model(x.to(device), torch.full((len(x),), t, dtype=torch.long, device=device)).cpu()
            if clip is not None:
                # Limit the estimate of the data, and use the noise that belongs to it. Otherwise both contradict.
                limited = ((x - sigma[t] * predict) / torch.sqrt(alpha_bar[t])).clamp(-clip, clip)
                predict = (x - torch.sqrt(alpha_bar[t]) * limited) / sigma[t]
            if ddim:
                # Estimate x_0, then add the noise of the next timestep to visit.
                x = (x - sigma[t] * predict) / torch.sqrt(alpha_bar[t])
                if i > 0:
                    x = torch.sqrt(alpha_bar[visited[i - 1]]) * x + sigma[visited[i - 1]] * predict
            else:
                x = 1 / torch.sqrt(alpha[t]) * (x - (beta[t] / sigma[t]) * predict)
                if t > 0:
                    x = x + torch.sqrt(posterior_variance[t - 1]) * torch.randn_like(x)
            if i in save_steps:
                saved.append(x.clone())
    finally:
        for m, training in modes:
            m.training = training
    return x, saved


class TimestepEmbedding(nn.Module):
    """
    Sinusoidal embedding for timesteps.

    This module generates sinusoidal embeddings for each timestep, similar to positional encodings used in Transformers.

    Parameters
    ----------
    embed_dim : int
        Dimension of the embedding vector.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.diffusion import TimestepEmbedding
    >>> TimestepEmbedding(32)(torch.tensor([0, 10, 999])).shape
    torch.Size([3, 32])
    """

    def __init__(self, embed_dim):
        super(TimestepEmbedding, self).__init__()
        self.embed_dim = embed_dim
        self.linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, t: Tensor) -> Tensor:
        """
        Forward pass for timestep embedding.

        Parameters
        ----------
        t : Tensor
            Timestep tensor of shape (batch_size,) or higher.

        Returns
        -------
        Tensor
            Embedded timestep tensor of shape (batch_size, embed_dim).
        """
        if t.dim() > 1:
            t = t.view(-1)  # Ensure t is (batch_size,)

        half_dim = self.embed_dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=t.device) * -emb_scale)
        emb = t[:, None].float() * emb[None, :]  # (batch_size, half_dim)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # (batch_size, embed_dim)

        emb = self.linear(emb)  # (batch_size, embed_dim)

        return emb


class DDPM(AutoEncoder):
    """
    Denoising Diffusion Probabilistic Model (DDPM) implemented as an AutoEncoder.

    This model integrates timestep embeddings into the bottleneck of the AutoEncoder architecture,
    allowing the model to condition on the diffusion timestep during training. Convert it with
    `DimConverter(model).convert("2d -> 1d")` for signals.

    Parameters
    ----------
    block : Type[Union[UNetBlock, nn.Module]]
        The block type to use in the AutoEncoder (e.g., UNetBlock).
    ch_in : int
        Number of input channels.
    ch_out : int
        Number of output channels.
    width : int
        Base width of the network.
    layers : Sequence[int]
        Number of layers in each block.
    groups : int, optional
        Number of groups for group normalization, by default 1.
    dilation : int, optional
        Dilation rate for convolutions, by default 1.
    norm_layer : Callable[..., nn.Module], optional
        Normalization layer to use, by default nn.BatchNorm2d.
    skip_connect : bool, optional
        Whether to use skip connections, by default False.
    timestep_embed_dim : int, optional
        Dimension of the timestep embedding, by default 256.

    Attributes
    ----------
    timestep_embedding : TimestepEmbedding
        Module for generating timestep embeddings.
    t_embed_proj : nn.Linear
        Linear layer to project timestep embeddings to match the bottleneck dimensions.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.diffusion import DDPM
    >>> from zae_engine.nn_night.blocks import UNetBlock
    >>> model = DDPM(UNetBlock, ch_in=1, ch_out=1, width=8, layers=[1, 1, 1, 1], skip_connect=True)
    >>> model(torch.randn(2, 1, 32, 32), torch.tensor([10, 500])).shape
    torch.Size([2, 1, 32, 32])
    """

    def __init__(
        self,
        block: Type[Union[UNetBlock, nn.Module]],
        ch_in: int,
        ch_out: int,
        width: int,
        layers: Sequence[int],
        groups: int = 1,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] = nn.BatchNorm2d,
        skip_connect: bool = False,
        timestep_embed_dim: int = 256,  # Dimension of the timestep embedding
    ):
        # The model predicts noise, which is not limited to the range of a sigmoid.
        super(DDPM, self).__init__(
            block, ch_in, ch_out, width, layers, groups, dilation, norm_layer, skip_connect, act_layer=nn.Identity
        )

        # Timestep embedding module
        self.timestep_embedding = TimestepEmbedding(timestep_embed_dim)
        # Additional layer to project timestep embeddings to match bottleneck dimensions
        self.t_embed_proj = nn.Linear(timestep_embed_dim, width * 2 ** len(layers) * expansion_of(block))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for DDPM.

        Parameters
        ----------
        x : torch.Tensor
            Noised image (x_t) of shape (batch_size, channels, height, width).
        t : torch.Tensor
            Timestep tensor of shape (batch_size,).

        Returns
        -------
        torch.Tensor
            Predicted noise of shape (batch_size, channels, height, width).
        """
        # Ensure t is (batch_size,)
        if t.dim() > 1:
            t = t.view(-1)

        feat, skips = self.encode(x)
        feat = self.bottleneck(feat)

        # Timestep embedding
        t_emb = self.timestep_embedding(t)  # Shape: (batch_size, embed_dim)
        t_emb = self.t_embed_proj(t_emb)  # Shape: (batch_size, bottleneck channels)
        t_emb = t_emb.view(*t_emb.shape, *[1] * (feat.dim() - 2))  # One axis for each spatial axis
        feat = feat + t_emb  # Broadcasting addition

        return self.decode(feat, skips)


class DDPMTrainer(Trainer):
    """
    Trainer class specialized for DDPM training and sampling.

    It trains any model that takes `(x_t, t)` and predicts the noise. The batches come from `ForwardDiffusion`.
    Set the schedule with `noise_scheduling` before `generate`.

    Examples
    --------
    >>> import torch
    >>> from torch.utils.data import DataLoader
    >>> from zae_engine.data import CollateBase
    >>> from zae_engine.diffusion import DDPM, DDPMTrainer, ForwardDiffusion, NoiseScheduler
    >>> from zae_engine.nn_night.blocks import UNetBlock
    >>> schedule = NoiseScheduler(100)
    >>> # All in x_key, because the collator removes axes of size 1 from y_key.
    >>> collate = CollateBase(x_key=["x_t", "t", "noise"], y_key=[], aux_key=[], functions=[ForwardDiffusion(schedule)])
    >>> images = [{"pixel_values": torch.rand(1, 16, 16) * 2 - 1} for _ in range(8)]
    >>> model = DDPM(UNetBlock, ch_in=1, ch_out=1, width=8, layers=[1, 1, 1, 1], skip_connect=True)
    >>> trainer = DDPMTrainer(model, "cpu", "train", torch.optim.Adam(model.parameters()))
    >>> trainer.noise_scheduling(schedule)
    >>> trainer.run(n_epoch=1, loader=DataLoader(images, batch_size=4, collate_fn=collate))
    >>> samples, _ = trainer.generate(2, channels=1, height=16, width=16, ddim=True, steps=5)
    >>> samples.shape
    torch.Size([2, 1, 16, 16])
    """

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Perform a training step for DDPM.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch of data containing 'x_t', 'x0', 't', 'noise'.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing the loss and the model's output.
        """
        x_t = batch["x_t"]
        t = batch["t"]
        noise = batch.get("noise", None)

        output = self.model(x_t, t)  # Predicted noise
        loss = nn.MSELoss()(output, noise) if noise is not None else None

        return {"loss": loss, "output": output}

    def test_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Perform a testing step for DDPM.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            A batch of data containing 'x_t', 'x0', 't', 'noise'.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing the loss and the model's output.
        """
        return self.train_step(batch=batch)

    def noise_scheduling(self, noise_scheduler: NoiseScheduler) -> None:
        """
        Update the noise scheduler used by the trainer.

        Parameters
        ----------
        noise_scheduler : NoiseScheduler
            New noise scheduler to be used.
        """
        self.noise_scheduler = noise_scheduler

    def generate(
        self,
        n_samples: int,
        channels: int,
        height: int,
        width: Optional[int] = None,
        intermediate: int = 0,
        ddim: bool = False,
        steps: Optional[int] = None,
        clip: Optional[float] = None,
    ) -> Tuple[Tensor, List[Tensor]]:
        """
        Generate new samples using the trained diffusion model. The model stays in evaluation mode.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        channels : int
            Number of channels in the generated data.
        height : int
            Height of the generated images, or length of the generated signals.
        width : int, optional
            Width of the generated images. By default None, for signals.
        intermediate : int, optional
            Number of evenly spaced intermediate samples to save. See `sample`.
        ddim : bool, optional
            Whether to use DDIM sampling. If True, uses DDIM; otherwise, uses DDPM.
        steps : int, optional
            Number of denoising steps, only for DDIM. See `sample`.
        clip : float, optional
            Largest absolute value of the data. See `sample`.

        Returns
        -------
        Tuple[Tensor, List[Tensor]]
            Generated samples of shape (n_samples, channels, height, width), and the intermediate samples.
        """
        self.toggle("test")
        self.model.eval()
        shape = (n_samples, channels, height) if width is None else (n_samples, channels, height, width)
        return sample(
            lambda x, t: self.model(*self._to_device(x, t)),
            self.noise_scheduler,
            shape,
            ddim,
            steps,
            intermediate,
            clip,
        )
