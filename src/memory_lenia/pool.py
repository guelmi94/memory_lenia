"""Growing-CA-style sample pool, used by the pool-based training runs to
train for long-horizon persistence without unrolling the full horizon
from scratch every iteration.
"""
import numpy as np
import torch


class PyTorchSamplePool:
    def __init__(self, pool_size: int, seed_tensor: torch.Tensor):
        """
        pool_size: total number of slots in the pool (e.g. 256 or 512).
        seed_tensor: initial state, shape [B, C, H, W].
        """
        self.pool_size = pool_size
        self.seed = seed_tensor.detach().clone()
        self.device = seed_tensor.device
        self.B = seed_tensor.shape[0]

        num_repeats = int(np.ceil(pool_size / self.B))
        self.pool = self.seed.repeat(num_repeats, 1, 1, 1)[:pool_size].contiguous()

    def sample(self, batch_size: int):
        """Sample a random batch of indices and their states."""
        assert batch_size <= self.pool_size
        indices = torch.randperm(self.pool_size, device=self.device)[:batch_size]
        return indices, self.pool[indices].clone()

    def commit(self, indices: torch.Tensor, updated_batch: torch.Tensor) -> None:
        """Write evolved states back into the pool."""
        self.pool[indices] = updated_batch.detach().clone()
