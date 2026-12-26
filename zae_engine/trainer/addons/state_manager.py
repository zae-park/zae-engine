import os
import pickle
import zipfile
import torch
import safetensors.torch
from typing import Type

from .._lifecycle import AddOnSpec
from .core import AddOnBase, T


class StateManagerAddon(AddOnBase):
    """
    Add-on to manage model, optimizer, and scheduler state.

    This add-on provides functionality for saving and loading the state of the model,
    optimizer, and scheduler during training. It supports `.ckpt` and `.safetensor`
    formats for storing model weights.

    Parameters
    ----------
    save_path : str
        Path to the directory where the model, optimizer, and scheduler states will be saved.
    save_format : str, optional
        Format to save the model state, either 'ckpt' or 'safetensor'. Default is 'ckpt'.

    Methods
    -------
    save_state()
        Save the state of the model, optimizer, and scheduler.
    load_state(allow_legacy_pickle=False)
        Load trusted state files using restricted loading by default.
        Explicitly opt in only for trusted legacy optimizer/scheduler pickle files.
    save_model(filename: str)
        Save the model's state dictionary to a file.
    save_optimizer()
        Save the optimizer's state dictionary.
    save_scheduler()
        Save the scheduler's state dictionary.

    Notes
    -----
    This add-on automatically saves the model state whenever a better state is
    detected during training based on loss.

    Examples
    --------
    Adding StateManagerAddon to a Trainer:

    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import StateManagerAddon

    >>> MyTrainer = Trainer.add_on(StateManagerAddon)
    >>> trainer = MyTrainer(
    >>>     model=my_model,
    >>>     device='cuda',
    >>>     optimizer=my_optimizer,
    >>>     scheduler=my_scheduler,
    >>>     save_path='./checkpoints'
    >>> )
    >>> trainer.run(n_epoch=10, loader=train_loader)
    """

    addon_spec = AddOnSpec("zae.state_manager", provides={"checkpoint"})

    def __init__(self, save_path: str, save_format: str = "ckpt"):
        self.save_path = save_path
        self.save_format = save_format

    @classmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        class TrainerWithStateManager(base_cls):
            def __init__(self, *args, **kwargs):
                self.save_path = kwargs.pop("save_path")
                self.save_format = kwargs.pop("save_format", "ckpt")
                super().__init__(*args, **kwargs)
                if not os.path.exists(self.save_path):
                    os.makedirs(self.save_path)

            def check_better(self, cur_epoch: int, cur_loss: float) -> bool:
                is_better = super().check_better(cur_epoch, cur_loss)
                if is_better:
                    self.save_state()
                return is_better

            def save_model(self, filename: str) -> None:
                if self.save_format == "ckpt":
                    torch.save(self.model.state_dict(), filename)
                elif self.save_format == "safetensor":
                    safetensors.torch.save_file(self.model.state_dict(), filename)

            def save_optimizer(self) -> None:
                if self.optimizer is not None:
                    torch.save(self.optimizer.state_dict(), os.path.join(self.save_path, "optimizer.zae"))

            def save_scheduler(self) -> None:
                if self.scheduler is not None:
                    torch.save(self.scheduler.state_dict(), os.path.join(self.save_path, "scheduler.zae"))

            def save_result(self) -> None:
                # TODO: Save result for validation set (or test)
                pass

            def save_state(self) -> None:
                """
                Save the state of the model, optimizer, and scheduler.
                """
                self.save_model(os.path.join(self.save_path, f"model.{self.save_format}"))
                self.save_optimizer()
                self.save_scheduler()

            def load_state(self, *, allow_legacy_pickle: bool = False) -> None:
                """
                Load model, optimizer, and scheduler state from trusted files.

                New optimizer and scheduler files use torch serialization with
                restricted weights-only loading. Older raw pickle files require
                explicit `allow_legacy_pickle=True`. This must only be used for
                files whose provenance and integrity you trust; pickle may
                execute code. No automatic unsafe fallback is performed.
                """
                if type(allow_legacy_pickle) is not bool:
                    raise TypeError("allow_legacy_pickle must be a boolean")
                model_file = os.path.join(self.save_path, f"model.{self.save_format}")
                optimizer_file = os.path.join(self.save_path, "optimizer.zae")
                scheduler_file = os.path.join(self.save_path, "scheduler.zae")

                def read_auxiliary(filename):
                    # Inspect and read from the same opened handle, not two
                    # successive opens of a potentially replaced path.
                    with open(filename, "rb") as stream:
                        if zipfile.is_zipfile(stream):
                            stream.seek(0)
                            return torch.load(stream, map_location="cpu", weights_only=True)
                        if allow_legacy_pickle is not True:
                            raise ValueError(
                                f"Legacy or invalid state file {filename!r}. "
                                "Only for trusted legacy files, explicitly pass allow_legacy_pickle=True."
                            )
                        stream.seek(0)
                        return pickle.load(stream)

                # Read all present files before mutating model/optimizer/scheduler
                # state. Atomic application/resume belongs to P1-06.
                model_state = optimizer_state = scheduler_state = None
                if self.save_format == "ckpt" and os.path.exists(model_file):
                    model_state = torch.load(model_file, map_location="cpu", weights_only=True)
                elif self.save_format == "safetensor" and os.path.exists(model_file):
                    model_state = safetensors.torch.load_file(model_file, device="cpu")

                if self.optimizer is not None and os.path.exists(optimizer_file):
                    optimizer_state = read_auxiliary(optimizer_file)
                if self.scheduler is not None and os.path.exists(scheduler_file):
                    scheduler_state = read_auxiliary(scheduler_file)

                if model_state is not None:
                    self.model.load_state_dict(model_state)
                if optimizer_state is not None:
                    self.optimizer.load_state_dict(optimizer_state)
                if scheduler_state is not None:
                    self.scheduler.load_state_dict(scheduler_state)

        return TrainerWithStateManager
