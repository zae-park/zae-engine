import os
import signal
import threading
import warnings
from typing import Callable, Iterable, Union

from .._lifecycle import AddOnSpec
from .core import LifecycleAddon


class SignalHandlerAddon(LifecycleAddon):
    """
    Add-on that turns SIGINT (Ctrl+C) and SIGTERM into a safe stop of the current run.

    The first signal only requests a stop. The run ends before its next batch, add-ons clean up, and
    Trainer.run returns normally with trainer.stop_reason set. A second signal gets its original
    handling, for example a KeyboardInterrupt.

    Parameters
    ----------
    signals : iterable of str or signal.Signals, optional
        Signals to handle. Default is ("SIGINT", "SIGTERM").

    Notes
    -----
    - The interrupted epoch is not committed. Use StateManagerAddon with checkpoint_every to continue
      from the last saved epoch.
    - Your program keeps running after run returns. Check trainer.stop_reason to exit.
    - Original handlers are restored when the run ends, also after an error.
    - Signals that the process already ignores stay ignored.
    - Python only allows handlers in the main thread. Elsewhere a warning is issued and nothing changes.
    - SIGKILL and forced termination on Windows cannot be handled.
    - With MultiGPUAddon, all processes stop at the same batch. Other distributed runs are rejected.

    Examples
    --------
    >>> MyTrainer = Trainer.add_on(SignalHandlerAddon, StateManagerAddon)
    >>> trainer = MyTrainer(model, device, "train", optimizer, save_path="./checkpoints", checkpoint_every=1)
    >>> trainer.run(n_epoch=10, loader=train_loader)
    >>> if trainer.stop_reason:
    >>>     sys.exit(1)
    """

    addon_spec = AddOnSpec("zae.signal_handler")

    def __init__(self, *, signals: Iterable[Union[str, signal.Signals]] = ("SIGINT", "SIGTERM")):
        if isinstance(signals, str):
            raise TypeError("signals must be an iterable of signal names, not a single string.")
        self.signals = tuple(self._parse(value) for value in signals)
        self._previous, self._handler = {}, None

    def __getstate__(self):
        # Installed handlers belong to one process and are not sent to workers.
        return {**self.__dict__, "_previous": {}, "_handler": None}

    @staticmethod
    def _parse(value) -> signal.Signals:
        try:
            return signal.Signals[value] if isinstance(value, str) else signal.Signals(value)
        except (KeyError, ValueError):
            raise ValueError(f"Signal {value!r} does not exist on this platform.") from None

    def on_start(self, trainer, context):
        if context.world_size > 1 and trainer._distributed is None:
            raise RuntimeError("SignalHandlerAddon needs MultiGPUAddon in distributed training.")
        self.install(trainer.request_stop)

    def install(self, request_stop: Callable[[str], object]) -> None:
        """Replace the handlers until cleanup, passing the reason of the first signal to request_stop."""
        if threading.current_thread() is not threading.main_thread():
            warnings.warn("SignalHandlerAddon needs the main thread. Signals are not handled in this run.")
            return
        owner, received = os.getpid(), []

        def handle(signum, frame):
            # Only flags are set here. Anything slow or unsafe happens in the training loop.
            if os.getpid() != owner:
                # Forked data loader workers inherit this handler. The main process ends them after Ctrl+C.
                if signum != signal.SIGINT:
                    signal.signal(signum, signal.SIG_DFL)
                    signal.raise_signal(signum)
            elif received:
                self._restore()
                signal.raise_signal(signum)
            else:
                received.append(signum)
                request_stop(f"received {signal.Signals(signum).name}")

        self._handler = handle
        try:
            for signum in self.signals:
                previous = signal.getsignal(signum)
                # None means a handler that was not installed by Python and could not be restored.
                if previous is not None and previous is not signal.SIG_IGN:
                    self._previous[signum] = previous
                    signal.signal(signum, handle)
        except BaseException:
            self._restore()
            raise

    def _restore(self):
        # Entries stay until all handlers are back, because another signal may interrupt this and restore them first.
        for signum, previous in list(self._previous.items()):
            # Keep a handler that someone else installed during the run.
            if signal.getsignal(signum) is self._handler:
                signal.signal(signum, previous)
        self._previous = {}
        self._handler = None

    def cleanup(self, trainer, context):
        self._restore()
