import logging
from typing import List, Sequence, Type, Union

import torch

from .._lifecycle import AddOnSpec
from .core import AddOnBase
from .._trainer import T

logger = logging.getLogger(__name__)

_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def _supported(mode: str, devices: Sequence[torch.device]) -> bool:
    """Whether every device can run a mode without emulation."""
    if mode == "fp32":
        return True
    if any(device.type == "cuda" for device in devices):
        if any(device.type != "cuda" for device in devices):
            return False
        if mode == "fp16":
            return True
        for device in devices:
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    return False
        return True
    return mode == "bf16" and all(device.type == "cpu" for device in devices)


class PrecisionMixerAddon(AddOnBase):
    """
    Add-on for mixed precision training.

    The forward pass and the loss run under autocast. Backward, clipping, optimizer and scheduler
    steps follow the same path as in Trainer.

    Parameters
    ----------
    precision : Union[str, list], optional
        The same as calling ``set_precision``. Default is "auto".
        - "auto": On CUDA, bf16 if every device supports it natively, otherwise fp16. Elsewhere fp32.
        - "fp32": Full precision without autocast.
        - "fp16": Autocast to float16 with gradient scaling. Requires CUDA.
        - "bf16": Autocast to bfloat16 without gradient scaling. Requires CPU or a CUDA device with native support.
        - List: Priority order. The first supported mode is used (e.g., ["bf16", "fp16"]).

    Attributes
    ----------
    precision : list of str
        Supported modes in priority order.
    active_precision : str
        The mode in use, which is the first entry of precision.
    scaler : torch.amp.GradScaler or None
        Gradient scaler, only present for fp16.

    Raises
    ------
    ValueError
        If a mode is unknown, or none of the requested modes is supported.

    Notes
    -----
    - Trainer gets the method ``set_precision``. It is only needed for another precision than "auto".
    - A warning is logged if a preferred mode is not supported and another one is used, also for "auto".
    - With fp16, gradients are unscaled before clipping. An update with non-finite gradients is skipped. It does
      not count as an optimizer update and does not advance a batch scheduler.
    - Reduced precision tensors returned by train_step and test_step are converted to float32 for the
      backward pass, logs and metrics.
    - Evaluation uses the same autocast mode without gradients.
    - Trainers that replace run_batch without calling super get no mixed precision.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import PrecisionMixerAddon
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         output = self.model(batch)
    ...         print(output.dtype)
    ...         return {"loss": output.float().square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> optimizer = torch.optim.Adam(model.parameters())
    >>> trainer = Task.add_on(PrecisionMixerAddon)(model=model, device="cpu", mode="train", optimizer=optimizer)
    >>> trainer.active_precision  # "auto" on CPU
    'fp32'
    >>> trainer.set_precision("bf16")  # or ["bf16", "fp16"]
    >>> trainer.run(n_epoch=1, loader=[torch.ones(4, 2)])
    torch.bfloat16
    >>> model.weight.dtype  # the weights stay in full precision
    torch.float32
    """

    addon_spec = AddOnSpec("zae.precision", exclusive={"precision"})

    @classmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        class PrecisionTrainer(base_cls):
            def __init__(self, *args, precision: Union[str, Sequence[str]] = "auto", **kwargs):
                super().__init__(*args, **kwargs)
                self.precision = self._determine_precision(precision)
                self.active_precision = self.precision[0]
                self.scaler = self._new_scaler() if self.active_precision == "fp16" else None
                self._scaler_in_use = False

            def set_precision(self, precision: Union[str, Sequence[str]]) -> None:
                """
                Change the precision, before run.

                Parameters
                ----------
                precision : Union[str, list]
                    "auto", "fp32", "fp16", "bf16" or a list in priority order. See PrecisionMixerAddon.

                Notes
                -----
                Call it before load_checkpoint, which restores the gradient scaler of fp16.

                .. versionadded:: 1.1.0
                """
                if self._run_state is not None:
                    raise RuntimeError("set_precision cannot change the precision during a run.")
                self.precision = self._determine_precision(precision)
                if self.precision[0] != self.active_precision:
                    self.active_precision = self.precision[0]
                    self.scaler = self._new_scaler() if self.active_precision == "fp16" else None
                    self._scaler_in_use = False

            def _autocast_device(self) -> str:
                return torch.device(self.device[self.primary_device_index]).type

            def _new_scaler(self):
                return torch.amp.GradScaler(self._autocast_device())

            def _determine_precision(self, precision) -> List[str]:
                """Return the supported modes of a request in priority order."""
                devices = [torch.device(device) for device in self.device]
                if precision == "auto":
                    modes = ["bf16", "fp16"] if all(d.type == "cuda" for d in devices) else ["fp32"]
                elif isinstance(precision, str):
                    modes = [precision]
                elif isinstance(precision, (list, tuple)) and precision:
                    modes = list(dict.fromkeys(precision))
                else:
                    raise ValueError(f"Invalid precision setting {precision!r}.")
                unknown = [mode for mode in modes if mode not in _DTYPES]
                if unknown:
                    raise ValueError(f"Unknown precision {unknown}. Choose from {list(_DTYPES)} or 'auto'.")
                supported = [mode for mode in modes if _supported(mode, devices)]
                if not supported:
                    raise ValueError(
                        f"Precision {modes} is not supported on {[str(d) for d in devices]}. "
                        "Use 'auto' or add 'fp32' as a fallback."
                    )
                skipped = modes[: modes.index(supported[0])]
                if skipped:
                    logger.warning(
                        "Training uses %s, because %s is not supported on %s.",
                        supported[0],
                        " and ".join(skipped),
                        ", ".join(map(str, devices)),
                    )
                return supported

            def _execute_batch(self, batch, /, **kwargs):
                if self.scaler is None or self.mode != "train":
                    return super()._execute_batch(batch, **kwargs)
                if self._scaler_in_use:
                    # The last batch failed or skipped its update after unscaling. Keep only the scale.
                    state = self.scaler.state_dict()
                    self.scaler = self._new_scaler()
                    self.scaler.load_state_dict(state)
                self._scaler_in_use = True
                super()._execute_batch(batch, **kwargs)

            def _forward_loss(self, batch):
                dtype = _DTYPES[self.active_precision]
                if dtype is None:
                    return super()._forward_loss(batch)
                with torch.autocast(self._autocast_device(), dtype=dtype):
                    step_dict = super()._forward_loss(batch)
                return {
                    k: v.float() if isinstance(v, torch.Tensor) and v.dtype in (torch.float16, torch.bfloat16) else v
                    for k, v in step_dict.items()
                }

            def _backward(self, loss):
                super()._backward(loss if self.scaler is None else self.scaler.scale(loss))

            def _clip_gradients(self):
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                super()._clip_gradients()

            def _apply_update(self):
                if self.scaler is None:
                    return super()._apply_update()
                before = self.scaler.get_scale()
                result = self.scaler.step(self.optimizer)
                self.scaler.update()
                self._scaler_in_use = False
                after = self.scaler.get_scale()
                # The scale only shrinks after an overflow, until it reaches zero.
                return result is not False and after >= before and after > 0

        if hasattr(base_cls, "set_precision"):
            del PrecisionTrainer.set_precision  # the method of the user stays, and the argument does the same
        return PrecisionTrainer
