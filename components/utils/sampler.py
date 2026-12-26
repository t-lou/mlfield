"""Data order that depends only on the seed and the epoch, so that a resumed run continues it."""

import torch
from torch.utils.data import Sampler

# offset between the random streams of different (seed, epoch) pairs
EPOCH_SEED_STEP = 100_003


class EpochSampler(Sampler):
    """A new permutation per epoch, a function of ``(seed, epoch)``.

    ``DataLoader(shuffle=True, generator=...)`` restarts its order with the first epoch's permutation when a run is
    resumed. Call ``set_epoch`` before each epoch; without it the epoch advances on every iteration.
    """

    def __init__(self, num_samples: int, seed: int = 0):
        self.num_samples, self.seed, self.epoch = num_samples, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + EPOCH_SEED_STEP * self.epoch)
        self.epoch += 1
        return iter(torch.randperm(self.num_samples, generator=generator).tolist())
