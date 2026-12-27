import inspect
from functools import partial
from typing import Callable, List, Tuple, Type, Union, Sequence, Optional
from collections import OrderedDict

import torch
import torch.nn as nn
from torch import Tensor

from . import cnn
from ...nn_night import blocks as blk


def _gives_feature(block) -> bool:
    """Whether forward of a block can also return the tensor before downsampling, as in UNetBlock."""
    while isinstance(block, partial):
        block = block.func
    return "return_feature" in inspect.signature(block.forward).parameters


class AutoEncoder(nn.Module):
    """
    A flexible AutoEncoder architecture with optional skip connections for U-Net style implementations.

    Parameters
    ----------
    block : Type[Union[blk.UNetBlock, nn.Module]]
        The basic building block for the encoder and decoder (e.g., ResNet block or UNetBlock).
    ch_in : int
        Number of input channels.
    ch_out : int
        Number of output channels.
    width : int
        Base width for the encoder and decoder layers.
    layers : Sequence[int]
        Number of blocks in each stage of the encoder and decoder. The number of stages is free. Every stage halves
        the resolution, so the input size should be divisible by 2 ** len(layers).
    groups : int, optional
        Number of groups for the convolutions of the blocks. Default is 1.
    dilation : int, optional
        Dilation of the blocks in the encoder, bottleneck and decoder. Default is 1.
    norm_layer : Callable[..., nn.Module], optional
        Normalization layer to use. Default is `nn.BatchNorm2d`.
    skip_connect : bool, optional
        If True, adds skip connections for U-Net style. Default is False. See Notes.

    Attributes
    ----------
    encoder : nn.Module
        The encoder module that encodes the input image.
    bottleneck : nn.Module
        The bottleneck layer between the encoder and decoder.
    decoder : nn.ModuleList
        The decoder module that reconstructs the input image.
    feature_vectors : list
        Filled by hooks when a subclass calls `self.encoder(x)`. Kept for subclasses written for release 0.7.6.
    up_pools : nn.ModuleList
        List of transposed convolution layers for upsampling in the decoder.
    fc : nn.Conv2d
        The final output convolutional layer.
    sig : nn.Sigmoid
        Sigmoid activation function for the output.
    hook_handles : OrderedDict
        Handles of the hooks that fill `feature_vectors`. `encode` and `forward` do not need them.

    Notes
    -----
    Blocks follow the contract in `CNNBase`. With `skip_connect`, each decoder stage also receives a feature of the
    encoder with the same resolution. If forward of the block has the parameter `return_feature`, as in UNetBlock, this
    is the output of the first block of a stage before downsampling. For other blocks it is the input of the stage.

    To change what happens between encoder and decoder, override forward and use `encode` and `decode`.
    """

    def __init__(
        self,
        block: Type[Union[blk.UNetBlock, nn.Module]],
        ch_in: int,
        ch_out: int,
        width: int,
        layers: Sequence[int],
        groups: int = 1,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] = nn.BatchNorm2d,
        skip_connect: bool = False,
    ):
        super(AutoEncoder, self).__init__()

        self.encoder = cnn.CNNBase(
            block=block,
            ch_in=ch_in,
            ch_out=ch_out,
            width=width,
            layers=layers,
            groups=groups,
            dilation=dilation,
            norm_layer=norm_layer,
        )

        # Only the stages of the encoder are used. The classifier stays, so that files of saved weights remain valid, but
        # distributed training would wait for its gradients.
        self.encoder.fc.requires_grad_(False)

        self.skip_connect = skip_connect
        self.encoder.stem = nn.Identity()
        self.encoder.body[0] = self.encoder.make_body(blocks=[block] * layers[0], ch_in=ch_in, ch_out=width, stride=2)

        self.feature_vectors = []
        self.hook_handles = OrderedDict()
        self._block_gives_feature = _gives_feature(block)
        self._decoder_takes_skips = skip_connect  # setting skip_connect later does not change the decoder
        if skip_connect and self._block_gives_feature:
            for i, e in enumerate(self.encoder.body):
                handle = e[0].relu2.register_forward_hook(self.feature_hook)
                self.hook_handles[f"Enc{i}"] = handle
        handle = self.encoder.body[-1].register_forward_hook(self.feature_output_hook)
        self.hook_handles[f"BottleNeck"] = handle

        expansion = cnn.expansion_of(block)
        widths = [width * 2**i for i in range(len(layers) + 1)]
        options = {"groups": groups, "norm_layer": norm_layer}
        if dilation != 1:
            options["dilation"] = dilation
        self.bottleneck = block(widths[-2] * expansion, widths[-1], **options)

        up_pools = []
        decoder = []
        for i, l in enumerate(layers):
            if not skip_connect:
                ch_skip = 0
            elif self._block_gives_feature:
                ch_skip = widths[i] * expansion
            else:
                ch_skip = widths[i - 1] * expansion if i else ch_in
            up_pools.append(nn.ConvTranspose2d(widths[i + 1] * expansion, widths[i], kernel_size=2, stride=2))
            decoder.append(self.encoder.make_body([block] * l, ch_in=widths[i] + ch_skip, ch_out=widths[i]))
        self.up_pools = nn.ModuleList(reversed(up_pools))
        self.decoder = nn.ModuleList(reversed(decoder))

        self.fc = nn.Conv2d(in_channels=width * expansion, out_channels=ch_out, kernel_size=1)
        self.sig = nn.Sigmoid()

    def feature_hook(self, module, input_tensor, output_tensor):
        """
        Hooks intermediate feature maps for skip connections.
        """
        self.feature_vectors.append(input_tensor[0])

    def feature_output_hook(self, module, input_tensor, output_tensor):
        """
        Hooks the final feature map before bottleneck.
        """
        self.feature_vectors.append(output_tensor)

    def remove_hooks(self):
        """
        Removes all hooks registered in the encoder and bottleneck.
        """
        for handle in self.hook_handles.values():
            handle.remove()
        self.hook_handles = {}

    def get_hooks(self):
        """
        Returns the list of encoder and bottleneck hook handles.
        """
        return self.hook_handles

    def encode(self, x: Tensor) -> Tuple[Tensor, List[Tensor]]:
        """
        Run the encoder.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor. Shape: (batch_size, channels, height, width).

        Returns
        -------
        Tuple[Tensor, List[Tensor]]
            The input of the bottleneck, and the features for skip connections from high to low resolution. The list
            is empty without skip connections.
        """
        skips = []
        use_skips = self.skip_connect and self._decoder_takes_skips
        for stage in self.encoder.body:
            if not use_skips:
                x = stage(x)
            elif self._block_gives_feature:
                x, feature = stage[0](x, return_feature=True)
                skips.append(feature)
                for block in stage[1:]:
                    x = block(x)
            else:
                skips.append(x)
                x = stage(x)
        self.feature_vectors = []  # the hooks also ran
        return x, skips

    def decode(self, x: Tensor, skips: Sequence[Tensor] = ()) -> Tensor:
        """
        Run the decoder and the output layer.

        Parameters
        ----------
        x : torch.Tensor
            The output of the bottleneck.
        skips : Sequence[Tensor], optional
            The features returned by encode.

        Returns
        -------
        torch.Tensor
            The reconstructed output tensor. Shape: (batch_size, channels, height, width).
        """
        skips = list(skips)
        for up_pool, stage in zip(self.up_pools, self.decoder):
            x = up_pool(x)
            if skips:
                x = torch.cat((x, skips.pop()), dim=1)
            x = stage(x)
        return self.sig(self.fc(x))

    def forward(self, x):
        """
        Defines the forward pass of the autoencoder.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor. Shape: (batch_size, channels, height, width).

        Returns
        -------
        torch.Tensor
            The reconstructed output tensor. Shape: (batch_size, channels, height, width).
        """
        feat, skips = self.encode(x)
        return self.decode(self.bottleneck(feat), skips)


class VAE(AutoEncoder):
    """
    Variational AutoEncoder (VAE) architecture extending AutoEncoder with optional Conditional functionality.

    Parameters
    ----------
    block : Type[Union[blk.UNetBlock, nn.Module]]
        The basic building block for the encoder and decoder (e.g., ResNet block or UNetBlock).
    ch_in : int
        Number of input channels.
    ch_out : int
        Number of output channels.
    width : int
        Base width for the encoder and decoder layers.
    layers : Sequence[int]
        Number of blocks in each stage of the encoder and decoder. The number of stages is free. Every stage halves
        the resolution, so the input size should be divisible by 2 ** len(layers).
    encoder_output_shape : Sequence[int]
        The shape of the encoder's output (excluding batch size), e.g., [channels, height, width].
    condition_dim : int, optional
        Dimension of the condition vector (e.g., number of classes for one-hot encoding). Default is None.
    groups : int, optional
        Number of groups for the convolutions of the blocks. Default is 1.
    dilation : int, optional
        Dilation of the blocks in the encoder, bottleneck and decoder. Default is 1.
    norm_layer : Callable[..., nn.Module], optional
        Normalization layer to use. Default is `nn.BatchNorm2d`.
    skip_connect : bool, optional
        If True, adds skip connections for U-Net style. Default is False. See Notes of AutoEncoder.
    latent_dim : int, optional
        Dimension of the latent space. Default is 128.

    Attributes
    ----------
    encoder : nn.Module
        The encoder module that encodes the input image.
    bottleneck : nn.Module
        The bottleneck layer between the encoder and decoder.
    decoder : nn.ModuleList
        The decoder module that reconstructs the input image.
    feature_vectors : list
        Filled by hooks when a subclass calls `self.encoder(x)`. Kept for subclasses written for release 0.7.6.
    up_pools : nn.ModuleList
        List of transposed convolution layers for upsampling in the decoder.
    fc : nn.Conv2d
        The final output convolutional layer.
    sig : nn.Sigmoid
        Sigmoid activation function for the output.
    fc_mu : nn.Linear
        Fully connected layer to generate mean of latent distribution.
    fc_logvar : nn.Linear
        Fully connected layer to generate log variance of latent distribution.
    fc_z : nn.Linear
        Fully connected layer to map sampled latent variable back to encoder channels.
    encoder_output_shape : List[int]
        The shape of the encoder's output (excluding batch size), e.g., [channels, height, width].
    encoder_output_features : int
        Total number of features after flattening the encoder's output.
    condition_dim : int or None
        Dimension of the condition vector. If None, operates as standard VAE.
    """

    def __init__(
        self,
        block: Type[Union[blk.UNetBlock, nn.Module]],
        ch_in: int,
        ch_out: int,
        width: int,
        layers: Sequence[int],
        encoder_output_shape: Sequence[int],
        condition_dim: Optional[int] = None,
        groups: int = 1,
        dilation: int = 1,
        norm_layer: Callable[..., nn.Module] = nn.BatchNorm2d,
        skip_connect: bool = False,
        latent_dim: int = 128,
    ):
        super(VAE, self).__init__(
            block=block,
            ch_in=ch_in,
            ch_out=ch_out,
            width=width,
            layers=layers,
            groups=groups,
            dilation=dilation,
            norm_layer=norm_layer,
            skip_connect=skip_connect,
        )
        self.latent_dim = latent_dim
        self.encoder_output_shape = encoder_output_shape
        self.condition_dim = condition_dim

        # Calculate the total number of features from encoder_output_shape
        self.encoder_output_features = 1
        for dim in self.encoder_output_shape:
            self.encoder_output_features *= dim

        if self.condition_dim is not None:
            # If condition_dim is provided, adjust fc_mu and fc_logvar to accept condition
            self.fc_mu = nn.Linear(self.encoder_output_features + self.condition_dim, latent_dim)
            self.fc_logvar = nn.Linear(self.encoder_output_features + self.condition_dim, latent_dim)
            self.fc_z = nn.Linear(latent_dim + self.condition_dim, self.encoder_output_features)
        else:
            # Standard VAE without condition
            self.fc_mu = nn.Linear(self.encoder_output_features, latent_dim)
            self.fc_logvar = nn.Linear(self.encoder_output_features, latent_dim)
            self.fc_z = nn.Linear(latent_dim, self.encoder_output_features)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from N(0,1).

        Parameters
        ----------
        mu : torch.Tensor
            Mean of the latent distribution.
        logvar : torch.Tensor
            Log variance of the latent distribution.

        Returns
        -------
        torch.Tensor
            Sampled latent variable z.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: Tensor, c: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Defines the forward pass of the VAE or CVAE.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor. Shape: (batch_size, channels, height, width).
        c : torch.Tensor or None, optional
            The condition tensor. Shape: (batch_size, condition_dim). If None, operates as standard VAE.

        Returns
        -------
        Tuple[Tensor, Tensor, Tensor]
            The reconstructed output tensor, along with mu and logvar.
        """
        if self.condition_dim is not None:
            if c is None:
                raise ValueError("Condition tensor 'c' must be provided when 'condition_dim' is set.")
            if c.size(1) != self.condition_dim:
                raise ValueError(
                    f"Condition tensor 'c' has incorrect dimension {c.size(1)}, expected {self.condition_dim}."
                )

        feat, skips = self.encode(x)
        flat = feat.flatten(1)  # Shape: (batch_size, encoder_output_features)
        if self.condition_dim is not None:
            flat = torch.cat([flat, c], dim=1)
        mu, logvar = self.fc_mu(flat), self.fc_logvar(flat)

        z = self.reparameterize(mu, logvar)  # Shape: (batch_size, latent_dim)
        if self.condition_dim is not None:
            z = torch.cat([z, c], dim=1)
        feat = self.fc_z(z).view(-1, *self.encoder_output_shape)
        return self.decode(self.bottleneck(feat), skips), mu, logvar
