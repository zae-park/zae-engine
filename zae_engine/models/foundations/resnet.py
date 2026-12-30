from importlib import import_module
from typing import OrderedDict

import torch
import torch.nn as nn

from ..builds import cnn
from ..converter import dim_converter
from ...nn_night import blocks

res_map = {
    18: {"block": blocks.BasicBlock, "layers": [2, 2, 2, 2]},
    34: {"block": blocks.BasicBlock, "layers": [3, 4, 6, 3]},
    50: {"block": blocks.Bottleneck, "layers": [3, 4, 6, 3]},
    101: {"block": blocks.Bottleneck, "layers": [3, 4, 23, 3]},
    152: {"block": blocks.Bottleneck, "layers": [3, 8, 36, 3]},
}


def resnet_deco(n):
    """
    Decorator to wrap ResNet model creation functions with predefined configurations.

    Parameters
    ----------
    n : int
        The number of layers for the ResNet model.

    Returns
    -------
    function
        Wrapped function with ResNet configurations.
    """

    def wrapper(func):
        def wrap(*args, **kwargs):
            out = func(*args, **res_map[n], **kwargs)
            return out

        return wrap

    return wrapper


def __weight_mapper(src_weight: [OrderedDict | dict], dst_weight: [OrderedDict | dict]):
    """
    Map source weights to destination model weights.

    Parameters
    ----------
    src_weight : OrderedDict or dict
        Source model weights.
    dst_weight : OrderedDict or dict
        Destination model weights.

    Returns
    -------
    OrderedDict or dict
        Updated destination model weights.
    """

    for k, v in src_weight.items():

        if k.startswith("layer"):
            k = (
                k.replace("layer1", "body.0")
                .replace("layer2", "body.1")
                .replace("layer3", "body.2")
                .replace("layer4", "body.3")
            )
            k = k.replace(".bn", ".norm")
        elif k.startswith("fc"):
            pass
        else:
            k = "stem." + k
            k = k.replace("conv1", "0").replace("bn1", "1")

        dst_weight[k] = v
        # The convolutions of torchvision have no bias, but those of the blocks do.
        bias = k.removesuffix("weight") + "bias"
        if bias in dst_weight and bias not in src_weight and k != "fc.weight":
            dst_weight[bias] = torch.zeros_like(dst_weight[bias])

    return dst_weight


def _load_imagenet(model: cnn.CNNBase, n: int) -> None:
    """Load the ImageNet weights of torchvision, without executing code from the file."""
    weights = getattr(import_module("torchvision.models"), f"ResNet{n}_Weights").IMAGENET1K_V1
    src_weight = weights.get_state_dict(progress=True, check_hash=True, map_location="cpu", weights_only=True)
    model.load_state_dict(__weight_mapper(src_weight, model.state_dict()), strict=True)


def resnet18(pretrained=False) -> cnn.CNNBase:
    """
    Create a ResNet-18 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the ResNet-18 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import resnet18
    >>> model = resnet18()  # pretrained=True downloads weights for ImageNet
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    He, K., Zhang, X., Ren, S., & Sun, J. (2016).
    Deep residual learning for image recognition.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
    """
    model = cnn.CNNBase(ch_in=3, ch_out=1000, width=64, groups=1, dilation=1, **res_map[18])
    if pretrained:
        _load_imagenet(model, 18)
    return model


def resnet34(pretrained=False) -> cnn.CNNBase:
    """
    Create a ResNet-34 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the ResNet-34 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import resnet34
    >>> model = resnet34()  # pretrained=True downloads weights for ImageNet
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    He, K., Zhang, X., Ren, S., & Sun, J. (2016).
    Deep residual learning for image recognition.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
    """
    model = cnn.CNNBase(ch_in=3, ch_out=1000, width=64, groups=1, dilation=1, **res_map[34])
    if pretrained:
        _load_imagenet(model, 34)
    return model


def resnet50(pretrained=False) -> cnn.CNNBase:
    """
    Create a ResNet-50 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the ResNet-50 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import resnet50
    >>> model = resnet50()  # pretrained=True downloads weights for ImageNet
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    He, K., Zhang, X., Ren, S., & Sun, J. (2016).
    Deep residual learning for image recognition.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
    """

    model = cnn.CNNBase(ch_in=3, ch_out=1000, width=64, groups=1, dilation=1, **res_map[50])
    if pretrained:
        _load_imagenet(model, 50)
    return model


def resnet101(pretrained=False) -> cnn.CNNBase:
    """
    Create a ResNet-101 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the ResNet-50 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import resnet101
    >>> model = resnet101()  # pretrained=True downloads weights for ImageNet
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    He, K., Zhang, X., Ren, S., & Sun, J. (2016).
    Deep residual learning for image recognition.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
    """

    model = cnn.CNNBase(ch_in=3, ch_out=1000, width=64, groups=1, dilation=1, **res_map[101])
    if pretrained:
        _load_imagenet(model, 101)
    return model


def resnet152(pretrained=False) -> cnn.CNNBase:
    """
    Create a ResNet-152 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, loads pre-trained weights from a specified checkpoint. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the ResNet-50 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import resnet152
    >>> model = resnet152()  # pretrained=True downloads weights for ImageNet
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    He, K., Zhang, X., Ren, S., & Sun, J. (2016).
    Deep residual learning for image recognition.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 770-778).
    """

    model = cnn.CNNBase(ch_in=3, ch_out=1000, width=64, groups=1, dilation=1, **res_map[152])
    if pretrained:
        _load_imagenet(model, 152)
    return model


def _inject(model: cnn.CNNBase, module, reduction: int, placement: str, **options) -> cnn.CNNBase:
    if placement not in ("block", "residual"):
        raise ValueError(f'placement must be "block" or "residual", but received {placement!r}.')
    for stage in model.body:
        for i, blk in enumerate(stage):
            if not isinstance(blk, (blocks.BasicBlock, blocks.Bottleneck)):
                continue
            if placement == "residual" and isinstance(blk, blocks.UNetBlock):
                raise ValueError('UNetBlock has no shortcut. Use placement="block".')
            attention = module(ch_in=blk.ch_out * blk.expansion, reduction=reduction, bias=True, **options)
            attention = dim_converter.DimConverter(attention).convert("1d -> 2d")
            if placement == "residual":
                blk.attention = attention
            else:
                stage[i] = nn.Sequential(blk, attention)
    return model


def se_injection(model: cnn.CNNBase, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Inject SE modules into the given ResNet model.

    Parameters
    ----------
    model : cnn.CNNBase
        The ResNet model to inject SE modules into.
    reduction : int, optional
        Ratio between the channels of a block and those inside of its SE module. Default is 8. The paper uses 16.
    placement : str, optional
        "block" puts the module after the whole block. "residual" applies it before the shortcut is added, as in the
        paper. Default is "block". Weights of one placement do not load into the other.

    Returns
    -------
    cnn.CNNBase
        The same model, with SE modules injected.
    """
    return _inject(model, blocks.SE1d, reduction, placement)


def cbam_injection(
    model: cnn.CNNBase,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Inject CBAM modules into the given ResNet model.

    Parameters
    ----------
    model : cnn.CNNBase
        The ResNet model to inject CBAM modules into.
    reduction : int, optional
        Ratio between the channels of a block and those inside of its channel attention. Default is 8. The paper
        uses 16.
    placement : str, optional
        "block" puts the module after the whole block. "residual" applies it before the shortcut is added, as in the
        paper. Default is "block". Weights of one placement do not load into the other.
    max_pool : bool, optional
        If True, the channel attention uses the maximum as well as the average, as in the paper. Default is False.
    spatial_norm : bool, optional
        If True, batch normalization follows the convolution of the spatial attention, as in the code of the authors.
        Default is False.

    Returns
    -------
    cnn.CNNBase
        The same model, with CBAM modules injected.
    """
    return _inject(model, blocks.CBAM1d, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)


def seresnet18(pretrained=False, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Create an SE-ResNet-18 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for SE modules. Default is False.
    reduction : int, optional
        Reduction ratio of the SE modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `se_injection`. The paper uses "residual". Default is "block".

    Returns
    -------
    cnn.CNNBase
        An instance of the SE-ResNet-18 model.

    References
    ----------
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-excitation networks.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
    """
    model = resnet18(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for SE module.")
    model = se_injection(model, reduction=reduction, placement=placement)
    return model


def seresnet34(pretrained=False, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Create an SE-ResNet-34 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for SE modules. Default is False.
    reduction : int, optional
        Reduction ratio of the SE modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `se_injection`. The paper uses "residual". Default is "block".

    Returns
    -------
    cnn.CNNBase
        An instance of the SE-ResNet-34 model.

    References
    ----------
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-excitation networks.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
    """
    model = resnet34(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for SE module.")
    model = se_injection(model, reduction=reduction, placement=placement)
    return model


def seresnet50(pretrained=False, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Create an SE-ResNet-50 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for SE modules. Default is False.
    reduction : int, optional
        Reduction ratio of the SE modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `se_injection`. The paper uses "residual". Default is "block".

    Returns
    -------
    cnn.CNNBase
        An instance of the SE-ResNet-50 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import seresnet50
    >>> model = seresnet50(reduction=16, placement="residual")  # as in the paper
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-excitation networks.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
    """

    model = resnet50(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for SE module.")
    model = se_injection(model, reduction=reduction, placement=placement)
    return model


def seresnet101(pretrained=False, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Create an SE-ResNet-101 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for SE modules. Default is False.
    reduction : int, optional
        Reduction ratio of the SE modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `se_injection`. The paper uses "residual". Default is "block".

    Returns
    -------
    cnn.CNNBase
        An instance of the SE-ResNet-101 model.

    References
    ----------
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-excitation networks.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
    """

    model = resnet101(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for SE module.")
    model = se_injection(model, reduction=reduction, placement=placement)
    return model


def seresnet152(pretrained=False, reduction: int = 8, placement: str = "block") -> cnn.CNNBase:
    """
    Create an SE-ResNet-152 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for SE modules. Default is False.
    reduction : int, optional
        Reduction ratio of the SE modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `se_injection`. The paper uses "residual". Default is "block".

    Returns
    -------
    cnn.CNNBase
        An instance of the SE-ResNet-152 model.

    References
    ----------
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-excitation networks.
    In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 7132-7141).
    """
    model = resnet152(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for SE module.")
    model = se_injection(model, reduction=reduction, placement=placement)
    return model


def cbamresnet18(
    pretrained=False,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Create a CBAM-ResNet-18 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for CBAM modules. Default is False.
    reduction : int, optional
        Reduction ratio of the CBAM modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `cbam_injection`. The paper uses "residual". Default is "block".
    max_pool, spatial_norm : bool, optional
        Options of the CBAM modules, as in `cbam_injection`. The code of the authors uses both. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the CBAM-ResNet-18 model.

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).
           CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """
    model = resnet18(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for CBAM module.")
    model = cbam_injection(model, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)
    return model


def cbamresnet34(
    pretrained=False,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Create a CBAM-ResNet-34 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for CBAM modules. Default is False.
    reduction : int, optional
        Reduction ratio of the CBAM modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `cbam_injection`. The paper uses "residual". Default is "block".
    max_pool, spatial_norm : bool, optional
        Options of the CBAM modules, as in `cbam_injection`. The code of the authors uses both. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the CBAM-ResNet-34 model.

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).
           CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """
    model = resnet34(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for CBAM module.")
    model = cbam_injection(model, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)
    return model


def cbamresnet50(
    pretrained=False,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Create a CBAM-ResNet-50 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for CBAM modules. Default is False.
    reduction : int, optional
        Reduction ratio of the CBAM modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `cbam_injection`. The paper uses "residual". Default is "block".
    max_pool, spatial_norm : bool, optional
        Options of the CBAM modules, as in `cbam_injection`. The code of the authors uses both. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the CBAM-ResNet-50 model.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models.foundations import cbamresnet50
    >>> model = cbamresnet50(reduction=16, placement="residual", max_pool=True, spatial_norm=True)  # as in the paper
    >>> model(torch.randn(1, 3, 64, 64)).shape
    torch.Size([1, 1000])

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).
           CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """
    model = resnet50(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for CBAM module.")
    model = cbam_injection(model, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)
    return model


def cbamresnet101(
    pretrained=False,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Create a CBAM-ResNet-101 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for CBAM modules. Default is False.
    reduction : int, optional
        Reduction ratio of the CBAM modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `cbam_injection`. The paper uses "residual". Default is "block".
    max_pool, spatial_norm : bool, optional
        Options of the CBAM modules, as in `cbam_injection`. The code of the authors uses both. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the CBAM-ResNet-101 model.

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).
           CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """
    model = resnet101(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for CBAM module.")
    model = cbam_injection(model, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)
    return model


def cbamresnet152(
    pretrained=False,
    reduction: int = 8,
    placement: str = "block",
    max_pool: bool = False,
    spatial_norm: bool = False,
) -> cnn.CNNBase:
    """
    Create a CBAM-ResNet-152 model with the option to load pre-trained weights.

    Parameters
    ----------
    pretrained : bool, optional
        If True, prints a message indicating no pre-trained weights for CBAM modules. Default is False.
    reduction : int, optional
        Reduction ratio of the CBAM modules. Default is 8. The paper uses 16.
    placement : str, optional
        "block" or "residual", as in `cbam_injection`. The paper uses "residual". Default is "block".
    max_pool, spatial_norm : bool, optional
        Options of the CBAM modules, as in `cbam_injection`. The code of the authors uses both. Default is False.

    Returns
    -------
    cnn.CNNBase
        An instance of the CBAM-ResNet-152 model.

    References
    ----------
    .. [1] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).
           CBAM: Convolutional Block Attention Module.
           In Proceedings of the European Conference on Computer Vision (ECCV) (pp. 3-19).
           https://arxiv.org/abs/1807.06521
    """
    model = resnet152(pretrained=pretrained)
    if pretrained:
        print("No pretrained weight for CBAM module.")
    model = cbam_injection(model, reduction, placement, max_pool=max_pool, spatial_norm=spatial_norm)
    return model
