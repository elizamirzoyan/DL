"""A fixed-capacity, class-balanced episodic memory."""
import torch

class ReplayBuffer:
    def __init__(self, capacity, num_classes, seed):
        if capacity < num_classes or capacity % num_classes:
            raise ValueError("Capacity must be a positive multiple of number of classes.")
        self.capacity = capacity
        self.per_class = capacity // num_classes
        self.generator = torch.Generator().manual_seed(seed)
        self.examples = {}

    def __len__(self):
        return sum(len(y) for _, y in self.examples.values())

    def add_task(self, dataset):
        x, y = dataset.tensors
        for label in y.unique().tolist():
            idx = torch.where(y == label)[0]
            sel = idx[torch.randperm(len(idx), generator=self.generator)[:self.per_class]]
            self.examples[label] = (x[sel].clone(), y[sel].clone())
        assert len(self) <= self.capacity

    def sample(self, n):
        x = torch.cat([v[0] for v in self.examples.values()])
        y = torch.cat([v[1] for v in self.examples.values()])
        # If the small buffer is smaller than a half-batch, sample with replacement.
        idx = (torch.randperm(len(y), generator=self.generator)[:n]
               if n <= len(y) else
               torch.randint(len(y), (n,), generator=self.generator))
        return x[idx], y[idx]

    def mix_batch(self, x, y, mix_ratio):
        """Replace part of the current batch, keeping its original total size."""
        if not len(self):
            return x, y
        n_replay = min(len(y)-1, round(len(y)*(1-mix_ratio)))
        if n_replay <= 0:
            return x, y
        rx, ry = self.sample(n_replay)
        return torch.cat([x[:-n_replay], rx]), torch.cat([y[:-n_replay], ry])
