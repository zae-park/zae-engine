from .core import AddOnBase
from .mpu import MultiGPUAddon
from .state_manager import StateManagerAddon
from .mix_precision import PrecisionMixerAddon


def __getattr__(name):
    if name in {"NeptuneLoggerAddon", "WandBLoggerAddon"}:
        from . import web_logger

        return getattr(web_logger, name)
    raise AttributeError(name)
