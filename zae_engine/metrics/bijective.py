from typing import Union, Tuple, List
import numpy as np
import torch

from .confusion import print_confusion_matrix
from .count import f_beta_from_mat as f_beta_

from zae_engine.operation import RunLengthCodec, Run, RunList


class BijectiveMetrix:
    """
    Compute bijective confusion matrix of given sequences.

    The surjective operation projects every run in prediction onto label and checks IoU.
    The injective projection is the opposite.

    Runs of the same class with a gap of up to 5 samples count as one. Runs shorter than `th_run_length` are ignored.

    Parameters
    ----------
    prediction : Union[np.ndarray, torch.Tensor]
        Sequence of predicted labels.
    label : Union[np.ndarray, torch.Tensor]
        Sequence of true labels.
    num_classes : int
        The number of classes.
    th_run_length : int, optional
        The minimum length of runs to be considered. Default is 2.

    Attributes
    ----------
    bijective_run_pair : torch.Tensor
        The bijective pairs of runs between prediction and label.
    injective_run_pair : torch.Tensor
        The injective mapping from prediction to label.
    surjective_run_pair : torch.Tensor
        The surjective mapping from label to prediction.
    injective_mat : np.ndarray
        The confusion matrix from injective mapping.
    surjective_mat : np.ndarray
        The confusion matrix from surjective mapping.
    bijective_mat : np.ndarray
        The confusion matrix from bijective mapping.
    bijective_f1 : float
        The F1 score from bijective mapping.
    injective_f1 : float
        The F1 score from injective mapping.
    surjective_f1 : float
        The F1 score from surjective mapping.
    bijective_acc : float
        The accuracy from bijective mapping.
    injective_acc : float
        The accuracy from injective mapping.
    surjective_acc : float
        The accuracy from surjective mapping.
    """

    def __init__(
        self,
        prediction: Union[np.ndarray, torch.Tensor],
        label: Union[np.ndarray, torch.Tensor],
        num_classes: int,
        th_run_length: int = 2,
    ):
        self.num_classes = num_classes
        self.eps = torch.finfo(torch.float32).eps
        assert prediction.shape == label.shape, f"Unmatched shape error. {prediction.shape} =/= {label.shape}"
        assert len(label.shape) == 1, f"Unexpected shape error. Expect 1-D array but receive {label.shape}."
        assert len(prediction) > 0, "Prediction array is empty."
        assert len(label) > 0, "Label array is empty."

        # merge_closed of the codec would also merge different classes.
        codec = RunLengthCodec(base_class=0, merge_closed=False)
        # Encode prediction and label
        self.pred_run_list = self._encode(codec, prediction, th_run_length)
        self.pred_runs = self.pred_run_list.all_runs
        self.pred_array = np.array(codec.decode(self.pred_run_list))
        self.label_run_list = self._encode(codec, label, th_run_length)
        self.label_runs = self.label_run_list.all_runs
        self.label_array = np.array(codec.decode(self.label_run_list))

        self.bijective_run_pair, self.injective_run_pair, self.surjective_run_pair = self.run_pairing()
        # Injective: pred --projection-> label
        self.injective_mat = self.map_and_confusion(self.pred_runs, self.label_array).transpose()
        self.injective_count = self.injective_mat.sum()
        # Surjective: pred <-projection-- label
        self.surjective_mat = self.map_and_confusion(self.label_runs, self.pred_array)
        self.surjective_count = self.surjective_mat.sum()
        # Bijective: using run_pair
        self.bijective_mat = self.bijective_confusion()
        self.bijective_count = self.bijective_mat.sum()
        self.bijective_f1 = f_beta_(self.bijective_mat[1:, 1:], beta=1, num_classes=self.num_classes)
        self.injective_f1 = f_beta_(self.injective_mat[1:, 1:], beta=1, num_classes=self.num_classes)
        self.surjective_f1 = f_beta_(self.surjective_mat[1:, 1:], beta=1, num_classes=self.num_classes)
        self.bijective_acc = self.bijective_mat[1:, 1:].trace() / (self.bijective_mat[1:, 1:].sum() + self.eps)
        self.injective_acc = self.injective_mat[1:, 1:].trace() / (self.injective_mat[1:, 1:].sum() + self.eps)
        self.surjective_acc = self.surjective_mat[1:, 1:].trace() / (self.surjective_mat[1:, 1:].sum() + self.eps)

    @classmethod
    def _encode(cls, codec: RunLengthCodec, sequence: Union[np.ndarray, torch.Tensor], sense: int) -> RunList:
        """Return the runs of a sequence without short runs, and without short gaps in the same class."""
        run_list = codec.encode([int(value) for value in sequence.tolist()], sense=sense)
        run_list.all_runs = cls._merge(run_list.all_runs)
        # Runs that were separated by a short run are neighbors now.
        run_list.all_runs = cls._merge(run_list.filtered())
        return run_list

    @staticmethod
    def _merge(runs: List[Run], tolerance: int = 5) -> List[Run]:
        merged = []
        for run in runs:
            previous = merged[-1] if merged else None
            if previous and previous.value == run.value and run.start_index - previous.end_index - 1 <= tolerance:
                merged[-1] = Run(previous.start_index, run.end_index, run.value)
            else:
                merged.append(run)
        return merged

    def run_pairing(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pair runs between prediction and label sequences whose IoU is above 0.5.

        Runs of one sequence do not overlap, so each run has at most one such partner. The three results are therefore
        equal.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A tuple containing bijective, injective, and surjective run pairs.
        """
        pairs = []
        i = j = 0
        while i < len(self.pred_runs) and j < len(self.label_runs):
            pred, label = self.pred_runs[i], self.label_runs[j]
            # end_index is the last sample of a run.
            intersection = min(pred.end_index, label.end_index) + 1 - max(pred.start_index, label.start_index)
            hull = max(pred.end_index, label.end_index) + 1 - min(pred.start_index, label.start_index)
            if 2 * intersection > hull:  # the hull of overlapping runs is their union
                pairs.append((i, j, pred.value, label.value))
            if pred.end_index < label.end_index:
                i += 1
            else:
                j += 1
        pairs = torch.tensor(np.array(pairs, dtype=np.int32).reshape(-1, 4))
        return pairs, pairs.clone(), pairs.clone()

    def map_and_confusion(self, x_runs: List[Run], y_array: np.ndarray) -> np.ndarray:
        """
        Map runs to label array and compute confusion matrix.

        Parameters
        ----------
        x_runs : List[Run]
            List of runs to map.
        y_array : np.ndarray
            Label array to map onto.

        Returns
        -------
        np.ndarray
            The confusion matrix.
        """
        confusion_mat = np.zeros((self.num_classes + 1, self.num_classes + 1), dtype=np.int32)
        for run in x_runs:
            start, end, x = run.start_index, run.end_index, run.value
            y_values = y_array[start : end + 1]
            if len(y_values) > 0:
                y = int(np.bincount(y_values).argmax())
            else:
                y = 0  # base class
            confusion_mat[x, y] += 1
        return confusion_mat

    def bijective_confusion(self) -> np.ndarray:
        """
        Compute confusion matrix using bijective mapping.

        Returns
        -------
        np.ndarray
            The confusion matrix.
        """
        confusion_mat = np.zeros((self.num_classes + 1, self.num_classes + 1), dtype=np.int32)
        for _, _, p, l in self.bijective_run_pair:
            confusion_mat[l, p] += 1
        return confusion_mat

    def summary(self, class_name: Union[Tuple, List] = None):
        """
        Print a summary of the bijective metrics.

        Parameters
        ----------
        class_name : Union[Tuple, List], optional
            Names of the classes for display. Default is None.
        """
        print(
            "\t\t# of samples in bijective confusion mat -> Bi: {bi} / Inj: {inj} / Sur: {sur}".format(
                bi=self.bijective_count, inj=self.injective_count, sur=self.surjective_count
            )
        )
        print(
            "\t\tF-beta score from bijective metric -> Bi: {bi:.2f}% / Inj: {inj:.2f}% / Sur: {sur:.2f}%".format(
                bi=100 * self.bijective_f1, inj=100 * self.injective_f1, sur=100 * self.surjective_f1
            )
        )
        print(
            "\t\tAccuracy from bijective metric -> Bi: {bi:.2f}% / Inj: {inj:.2f}% / Sur: {sur:.2f}%".format(
                bi=100 * self.bijective_acc, inj=100 * self.injective_acc, sur=100 * self.surjective_acc
            )
        )
        print_confusion_matrix(self.bijective_mat, class_name=class_name)
        num_catch = self.bijective_mat[1:, 1:].sum()
        print(
            "Beat Acc : %d / %d -> %.2f%%"
            % (num_catch, self.bijective_count, 100 * num_catch / (self.bijective_count + self.eps))
        )
        print()
