"""A dataset that loader workers can import. New processes cannot import the test modules on Windows."""

import random

import numpy as np
import torch
from torch.utils.data import Dataset


class Noise(Dataset):
    """Samples that depend on every random state."""

    def __len__(self):
        return 32

    def __getitem__(self, index):
        return torch.rand(3) + index + float(np.random.rand()) + random.random()
