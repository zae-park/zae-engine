from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from ...nn_night.blocks.unet_block import RSUBlock, resize_like

__all__ = ["NestedUNet"]
# https://arxiv.org/pdf/2005.09007


class NestedUNet(nn.Module):
    """
    Implementation of the U²-Net architecture.

    Parameters
    ----------
    in_ch : int, optional
        Number of input channels. Default is 3.
    out_ch : int, optional
        Number of output channels. Default is 1.
    width : Union[int, Sequence], optional
        Output channels of each decoder layer, from the first to the deepest one. The encoder layers have twice as many.
        An integer is doubled in each layer. Default is 32.
    heights : Sequence[int], optional
        List of RSU block heights for each encoder layer. Default is (7, 6, 5, 4, 4).
    dilation_heights : Sequence[int], optional
        List of dilation heights for each encoder layer. See RSUBlock. Default is (2, 2, 2, 2, 4).
    middle_width : Union[int, Sequence], optional
        List of middle channels for each RSU block. Default is (32, 32, 64, 128, 256).
    encoder_width : Sequence[int], optional
        Output channels of each encoder layer. The bottleneck has those of the last one. Default is twice `width`.
    decoder_middle_width : Sequence[int], optional
        Middle channels of the RSU blocks in the decoder, from the first to the deepest layer. Default is
        `middle_width`.
    original : bool, optional
        If True, computes as the authors of the paper do: RSU blocks with `original=True`, bilinear upsampling, a side
        output of the bottleneck, side outputs in the resolution of the input, and an output that fuses them. Any input
        size works. Default is False. For their channels as well, use `zae_engine.models.foundations.u2net`.

    Notes
    -----
    The model returns the output and its side outputs as a flat tuple, without a sigmoid. Side outputs start at the
    deepest decoder layer, and have its resolution. With `original` they start at the first layer, as in the paper, and
    end with the bottleneck. For deep supervision, add up the losses of all of them.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models import NestedUNet
    >>> model = NestedUNet(in_ch=3, out_ch=1, width=8, middle_width=(4, 4, 8, 8, 8))
    >>> outputs = model(torch.randn(2, 3, 128, 128))
    >>> len(outputs), outputs[0].shape
    (6, torch.Size([2, 1, 128, 128]))

    References
    ----------
    .. [1] Qin, X., Zhang, Z., Huang, C., Dehghan, M., Zaiane, O. R., & Jagersand, M. (2020).
            U2-Net: Going deeper with nested U-structure for salient object detection. Pattern recognition, 106, 107404.
            (https://arxiv.org/pdf/2005.09007)
    """

    def __init__(
        self,
        in_ch=3,
        out_ch=1,
        width: Union[int, Sequence] = 32,
        heights: Sequence[int] = (7, 6, 5, 4, 4),
        dilation_heights: Sequence[int] = (2, 2, 2, 2, 4),
        middle_width: Union[int, Sequence] = (32, 32, 64, 128, 256),
        encoder_width: Optional[Sequence[int]] = None,
        decoder_middle_width: Optional[Sequence[int]] = None,
        original: bool = False,
    ):
        super(NestedUNet, self).__init__()

        assert len(heights) == len(dilation_heights), "heights and dilation_heights must have the same length."

        self.original = original
        self.minimum_resolution = 1 if original else max([2 ** (h - 1 + i) for i, h in enumerate(heights)])
        self.num_layers = len(heights)

        # Encoder configuration
        self.encoder = nn.ModuleList()
        self.pool_layers = nn.ModuleList()
        self.encoder_channels = []

        # Channels of all layers, from the first to the deepest one
        n = len(heights)
        width = [width * 2**i for i in range(n)] if isinstance(width, int) else list(width)
        middle_width = [middle_width] * n if isinstance(middle_width, int) else list(middle_width)
        encoder_width = [2 * w for w in width] if encoder_width is None else list(encoder_width)
        # A longer list than heights has always been read from its end in the decoder.
        decoder_middle_width = middle_width[-n:] if decoder_middle_width is None else list(decoder_middle_width)
        assert (
            len(width) == len(encoder_width) == len(decoder_middle_width) == n <= len(middle_width)
        ), "The lists of channels must have the length of heights."

        def rsu(ch_in, ch_mid, ch_out, layer):
            height, dilation_height = heights[layer], dilation_heights[layer]
            return RSUBlock(ch_in, ch_mid, ch_out, height, dilation_height, original=original)

        ch = in_ch
        for i in range(n):
            self.encoder.append(rsu(ch, middle_width[i], encoder_width[i], i))
            self.pool_layers.append(nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=original))
            ch = encoder_width[i]

        # Bottleneck, with the same height as the last encoder layer
        self.bottleneck = rsu(ch, middle_width[n - 1], ch, -1)

        # Decoder configuration
        self.up_layers = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.decoder_channels = []
        for i in reversed(range(n)):
            channels = (ch + encoder_width[i], decoder_middle_width[i], width[i])  # with the skip connection
            if not original:
                self.up_layers.append(nn.Upsample(scale_factor=2))
            self.decoder.append(rsu(*channels, i))
            self.decoder_channels.append(channels)
            ch = width[i]

        # Output layer. The original one fuses the side outputs of all decoder layers and the bottleneck.
        self.out_conv = nn.Conv2d((n + 1) * out_ch if original else ch, out_ch, kernel_size=1)

        # Side outputs for deep supervision
        side_width = [encoder_width[-1], *width[::-1]] if original else width[::-1]
        self.side_layers = nn.ModuleList(nn.Conv2d(ch, out_ch, kernel_size=3, padding=1) for ch in side_width)

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "original"):  # pickled by release 0.8.0
            self.original = False

    def forward(self, x):
        encoder_features = []

        # Encoder path
        for i in range(self.num_layers):
            x = self.encoder[i](x)
            encoder_features.append(x)
            x = self.pool_layers[i](x)

        # Bottleneck
        x = self.bottleneck(x)
        if self.original:
            return self._decode_original(x, encoder_features)

        side_outputs = []

        # Decoder path
        for i in range(self.num_layers):
            x = self.up_layers[i](x)
            enc_feat = encoder_features[self.num_layers - i - 1]

            x = torch.cat([x, enc_feat], dim=1)
            x = self.decoder[i](x)

            # Generate side output
            side_output = self.side_layers[i](x)
            side_outputs.append(side_output)

        # Final output
        out = self.out_conv(x)

        return out, *side_outputs

    def _decode_original(self, x, encoder_features):
        features = [x]
        for skip, stage in zip(reversed(encoder_features), self.decoder):
            features.append(stage(torch.cat([resize_like(features[-1], skip), skip], dim=1)))

        sides = [layer(feature) for layer, feature in zip(self.side_layers, features)][::-1]
        sides = [sides[0], *(resize_like(side, sides[0]) for side in sides[1:])]
        return self.out_conv(torch.cat(sides, dim=1)), *sides
