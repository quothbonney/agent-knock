import torch
import numpy as np
from torch.utils.data import Sampler


class ActiveLearningSampler(Sampler):

    def __init__(self, dataset, batch_size=1, active_ratio=0.5):
        self.dataset = dataset
        self.batch_size = batch_size
        self.active_ratio = active_ratio

    def __iter__(self):
        n_base = len(self.dataset.base_dataset)
        n_active = len(self.dataset.active_samples)
        if n_active == 0:
            return iter(torch.randperm(n_base).tolist())
        base_indices = torch.randperm(n_base).tolist()
        active_indices = (torch.randperm(n_active) + n_base).tolist()
        n_total_desired = int(n_active / self.active_ratio)
        n_base_needed = n_total_desired - n_active
        if n_base_needed > n_base:
            combined = base_indices + active_indices
        else:
            combined = base_indices[:n_base_needed] + active_indices
        np.random.shuffle(combined)
        return iter(combined)

    def __len__(self):
        n_base = len(self.dataset.base_dataset)
        n_active = len(self.dataset.active_samples)
        if n_active == 0:
            return n_base
        return int(n_active / self.active_ratio)
