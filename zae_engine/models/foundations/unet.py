from typing import OrderedDict, Union

import torch

from ..builds import NestedUNet, autoencoder
from ...nn_night import blocks

checkpoint_map = {
    "brain": "https://github.com/mateuszbuda/brain-segmentation-pytorch/releases/download/v1.0/unet-e012d006.pt",
    "mask": "https://github.com/milesial/Pytorch-UNet/releases/download/v3.0/unet_carvana_scale0.5_epoch2.pth",
    "scale0.5": "https://github.com/milesial/Pytorch-UNet/releases/download/v3.0/unet_carvana_scale0.5_epoch2.pth",
    "scale1.0": "https://github.com/milesial/Pytorch-UNet/releases/download/v3.0/unet_carvana_scale1.0_epoch2.pth",
}

unet_map = {
    "brain": {
        "block": blocks.UNetBlock,
        "ch_in": 3,
        "ch_out": 1,
        "width": 32,
        "layers": [1, 1, 1, 1],
        "skip_connect": True,
    },
    "mask": {
        "block": blocks.UNetBlock,
        "ch_in": 3,
        "ch_out": 2,
        "width": 64,
        "layers": [1, 1, 1, 1],
        "skip_connect": True,
    },
}


def _brain_weight_mapper(src_weight: [OrderedDict | dict], dst_weight: [OrderedDict | dict]):
    """
    Map source weights to the destination model's weight dictionary, adjusting key names as needed.

    This function is used to map the keys of the pre-trained weights to the keys expected by the model.

    Parameters
    ----------
    src_weight : Union[OrderedDict, dict]
        Source model's state dictionary containing the pre-trained weights.
    dst_weight : Union[OrderedDict, dict]
        Destination model's state dictionary to which the pre-trained weights will be mapped.

    Returns
    -------
    Union[OrderedDict, dict]
        The updated destination model's state dictionary with the mapped pre-trained weights.
    """
    mapped = set()
    for k, v in src_weight.items():
        if k.startswith(prefix := "encoder"):
            k = (
                k.replace(f"{prefix}1.enc1", f"{prefix}.body.0.0.")
                .replace(f"{prefix}2.enc2", f"{prefix}.body.1.0.")
                .replace(f"{prefix}3.enc3", f"{prefix}.body.2.0.")
                .replace(f"{prefix}4.enc4", f"{prefix}.body.3.0.")
            )
        elif k.startswith("bottleneck"):
            k = k.replace(f".bottleneck", ".")
        elif k.startswith("up"):
            k = (
                k.replace(f"upconv4", f"up_pools.0")
                .replace(f"upconv3", f"up_pools.1")
                .replace(f"upconv2", f"up_pools.2")
                .replace(f"upconv1", f"up_pools.3")
            )
        elif k.startswith(prefix := "decoder"):
            k = (
                k.replace(f"{prefix}1.dec1", f"{prefix}.3.0.")
                .replace(f"{prefix}2.dec2", f"{prefix}.2.0.")
                .replace(f"{prefix}3.dec3", f"{prefix}.1.0.")
                .replace(f"{prefix}4.dec4", f"{prefix}.0.0.")
            )
        else:
            k = k.replace("conv", "fc")

        if k in dst_weight.keys():
            dst_weight[k] = v
            mapped.add(k)
        else:
            print(k)

    # The convolutions of the original model have no bias, but those of the blocks do.
    for k in mapped:
        bias = k.removesuffix("weight") + "bias"
        if bias in dst_weight and bias not in mapped:
            dst_weight[bias] = torch.zeros_like(dst_weight[bias])

    return dst_weight


def unet_brain(pretrained: bool = False) -> autoencoder.AutoEncoder:
    """
    Create a U-Net model with the option to load pre-trained weights.

    The U-Net model is a type of convolutional neural network developed for biomedical image segmentation.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import unet_brain
    >>> model = unet_brain()  # pretrained=True downloads weights for brain MRI
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1, 64, 64])

    References
    ----------
    .. [1] Olaf Ronneberger, Philipp Fischer, and Thomas Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation,"
       in MICCAI 2015. (https://arxiv.org/abs/1505.04597)

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    zae_engine.models.autoencoder.AutoEncoder
        An instance of the AutoEncoder model with U-Net architecture.
    """
    model = autoencoder.AutoEncoder(
        block=blocks.UNetBlock, ch_in=3, ch_out=1, width=32, layers=[1, 1, 1, 1], skip_connect=True
    )
    if pretrained:
        src_weight = torch.hub.load_state_dict_from_url(
            checkpoint_map["brain"], progress=True, map_location="cpu", weights_only=True
        )
        dst_weight = _brain_weight_mapper(src_weight, model.state_dict())
        model.load_state_dict(dst_weight, strict=True)
    return model


def u2net(ch_in: int = 3, ch_out: int = 1) -> NestedUNet:
    """
    Create a U²-Net with the channels and computation of the paper. There are no pretrained weights.

    Parameters
    ----------
    ch_in : int, optional
        Number of input channels. Default is 3.
    ch_out : int, optional
        Number of output channels. Default is 1.

    Returns
    -------
    NestedUNet
        A model that returns the fused output and six side outputs, from the first decoder layer to the bottleneck. All
        have the resolution of the input. They are logits: apply a sigmoid for the probabilities of the paper. Train it
        with the sum of ``binary_cross_entropy_with_logits`` over all seven outputs.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import u2net
    >>> model = u2net(ch_in=3, ch_out=1)
    >>> outputs = model(torch.randn(1, 3, 64, 64))
    >>> len(outputs), outputs[0].shape  # the final prediction comes first
    (7, torch.Size([1, 1, 64, 64]))

    References
    ----------
    .. [1] Qin, X., Zhang, Z., Huang, C., Dehghan, M., Zaiane, O. R., & Jagersand, M. (2020).
            U2-Net: Going deeper with nested U-structure for salient object detection. Pattern recognition, 106, 107404.
            (https://arxiv.org/pdf/2005.09007)
    """
    return NestedUNet(
        in_ch=ch_in,
        out_ch=ch_out,
        width=(64, 64, 128, 256, 512),
        heights=(7, 6, 5, 4, 4),
        dilation_heights=(7, 6, 5, 4, 1),
        middle_width=(32, 32, 64, 128, 256),
        encoder_width=(64, 128, 256, 512, 512),
        decoder_middle_width=(16, 32, 64, 128, 256),
        original=True,
    )
