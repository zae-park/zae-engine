import contextlib
import os
import signal
import threading
import warnings
from typing import Callable, Iterable, Union

from torch.utils.data import DataLoader

from .._lifecycle import AddOnSpec
from .core import LifecycleAddon


class _IgnoreInterrupt:
    """
    A worker_init_fn that ignores SIGINT before it calls the one of the user.

    Ctrl+C reaches the loader workers too. One that ends while it holds a lock shared with the main process never
    releases it, and the main process then waits for it without end. The main process ends the workers instead.
    """

    def __init__(self, init_fn):
        self.init_fn = init_fn

    def __call__(self, worker_id):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if self.init_fn is not None:
            self.init_fn(worker_id)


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
    - Workers of a torch DataLoader that start during the run ignore SIGINT, on Windows as soon as they are ready. The
      main process ends them. This does not cover workers that exist before the run, which is possible with persistent_workers.
    - With MultiGPUAddon, all processes stop at the same batch. Other distributed runs are rejected.

    Examples
    --------
    >>> import signal, tempfile
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import SignalHandlerAddon, StateManagerAddon
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         signal.raise_signal(signal.SIGINT)  # as if Ctrl+C was pressed
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> trainer = Task.add_on(SignalHandlerAddon, StateManagerAddon)(
    ...     model,
    ...     "cpu",
    ...     "train",
    ...     torch.optim.Adam(model.parameters()),
    ...     save_path=tempfile.mkdtemp(),
    ...     checkpoint_every=1,
    ... )
    >>> trainer.run(n_epoch=10, loader=[torch.ones(4, 2)] * 3)
    >>> trainer.stop_reason
    'received SIGINT'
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

    @contextlib.contextmanager
    def _starting_workers(self, loader):
        if signal.SIGINT not in self._previous or not isinstance(loader, DataLoader) or not loader.num_workers:
            yield
            return
        init_fn = loader.worker_init_fn
        loader.worker_init_fn = _IgnoreInterrupt(init_fn)
        # New processes inherit blocked signals, so Ctrl+C cannot end a worker before it calls worker_init_fn. This
        # process gets a signal that arrives meanwhile right afterwards.
        blocks = hasattr(signal, "pthread_sigmask")  # not on Windows
        if blocks:
            from multiprocessing import resource_tracker

            resource_tracker.ensure_running()  # its start would unblock SIGINT again
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            yield
        finally:
            loader.worker_init_fn = init_fn
            if blocks:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)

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
