import re
from typing import Any, Dict, Optional

from .._lifecycle import AddOnSpec
from .core import LifecycleAddon


class WandBLoggerAddon(LifecycleAddon):
    """
    Add-on for real-time logging with Weights & Biases (WandB).

    Parameters
    ----------
    web_logger : dict, optional
        {"wandb": {...}} with the arguments of wandb.init. The same as calling ``set_wandb``.

    Notes
    -----
    - Trainer gets the method ``set_wandb`` for the settings of W&B. Without settings, nothing is logged.
    - Requires the web_log extra and a W&B login, or mode="offline" in the wandb arguments.
    - The W&B run opens when Trainer.run starts and is available as trainer.web_logger. It is closed when
      Trainer.run ends, and marked as failed after an error. Later calls of Trainer.run continue it.
    - Scalars of every training batch keep their names. Those of validation batches get the prefix ``valid_``, and
      those of the separate test mode ``test_``. Results of a completed epoch get the prefix ``epoch/``.

      .. versionchanged:: 1.0.0
          Validation values start with ``valid_`` instead of ``test_``.
    - A W&B run that was already active is used but not closed.
    - Resumable checkpoints contain the run ID, so resumed training continues the same W&B run.
    - In distributed training only rank 0 logs.

    Examples
    --------
    Needs the web_log extra and an account of Weights & Biases:

    >>> import torch  # doctest: +SKIP
    >>> from my_project import Task, model, train_loader  # doctest: +SKIP
    >>> from zae_engine.trainer.addons import WandBLoggerAddon  # doctest: +SKIP
    >>> optimizer = torch.optim.Adam(model.parameters())  # doctest: +SKIP
    >>> trainer = Task.add_on(WandBLoggerAddon)(  # doctest: +SKIP
    ...     model=model, device="cuda", mode="train", optimizer=optimizer
    ... )
    >>> trainer.set_wandb(project="my_project")  # doctest: +SKIP
    >>> trainer.run(n_epoch=10, loader=train_loader)  # doctest: +SKIP
    """

    addon_spec = AddOnSpec("zae.wandb_logger")
    _trainer_methods = ("set_wandb",)

    def __init__(self, *, web_logger: Optional[Dict[str, Dict[str, Any]]] = None):
        web_logger = web_logger or {}
        unknown = sorted(web_logger.keys() - {"wandb"})
        if unknown:
            raise ValueError(f"web_logger supports only the key 'wandb', got {unknown}.")
        self.params = dict(web_logger["wandb"] or {}) if "wandb" in web_logger else None
        self.run_id: Optional[str] = None
        self._run, self._owned, self._failed = None, False, False
        if self.params is not None:
            self._client()  # report a missing package before training

    def set_wandb(self, **settings) -> None:
        """
        Turn logging on, and change settings of W&B. Call it on the trainer, before run.

        Parameters
        ----------
        settings
            Arguments of wandb.init, such as ``project``, ``name`` and ``config``. What is left out stays as it is.

        Notes
        -----
        .. versionadded:: 1.1.0
        """
        self._client()  # report a missing package before training
        self.params = {**(self.params or {}), **settings}

    @staticmethod
    def _client():
        try:
            import wandb
        except ImportError as e:
            raise ImportError('WandBLoggerAddon needs W&B. Install it with pip install "zae-engine[web_log]".') from e
        return wandb

    def on_start(self, trainer, context):
        if self.params is None or context.rank != 0:
            return
        wandb = self._client()
        params = dict(self.params)
        if self.run_id is not None and params.get("id", self.run_id) == self.run_id:
            # Without resume, W&B overwrites the earlier data of the same run.
            params["id"] = self.run_id
            if params.get("resume") in (None, "never"):  # "never" is only meant for the first run
                params["resume"] = "allow"
            for origin in ("fork_from", "resume_from"):  # only for the first run, and not allowed with resume
                params.pop(origin, None)
        self._failed = False
        self._owned = wandb.run is None
        self._run = wandb.init(**params) if self._owned else wandb.run
        self.run_id = self._run.id
        trainer.web_logger = self._run

    def on_batch_end(self, trainer, context):
        if self._run is not None and context.metrics:
            prefix = "" if context.mode == "train" else f"{trainer._pass_name()}_"
            self._run.log({f"{prefix}{name}": value for name, value in context.metrics.items()})

    def on_epoch_commit(self, trainer, context):
        if self._run is not None:
            # A completed epoch has no results of the test mode. The context calls those of the validation test.
            names = {name: re.sub("^test_", "valid_", name) for name in context.metrics}
            metrics = {f"epoch/{names[name]}": value for name, value in context.metrics.items()}
            self._run.log({"epoch": context.completed_epochs, **metrics})

    def on_stop(self, trainer, context):
        if self._run is not None:
            self._run.summary["stop_reason"] = context.stop_reason

    def on_error(self, trainer, context, error):
        self._failed = True

    def cleanup(self, trainer, context):
        run, self._run = self._run, None
        if run is not None and self._owned:
            run.finish(exit_code=int(self._failed))

    def state_dict(self):
        return {} if self.run_id is None else {"run_id": self.run_id}

    def load_state_dict(self, state, version):
        self.run_id = state.get("run_id")
