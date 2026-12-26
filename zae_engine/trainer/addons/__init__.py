from .._lifecycle import AddOnSpec, HookResult, TrainingContext
from .._merger import AddOnError, AddOnMerger
from .core import AddOnBase, LifecycleAddon
from .mpu import MultiGPUAddon
from .state_manager import StateManagerAddon
from .mix_precision import PrecisionMixerAddon


def __getattr__(name):
    if name == "WandBLoggerAddon":
        from .web_logger import WandBLoggerAddon

        return WandBLoggerAddon
    raise AttributeError(name)
