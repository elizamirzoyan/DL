"""Fixed stratified split of Fashion-MNIST; official test is separate."""
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import FashionMNIST

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def build_tasks(cfg, split="train"):
    root = cfg["root"]
    num_tasks, k = cfg["num_tasks"], cfg["classes_per_task"]
    assert num_tasks * k == 10
    # Only load the split requested; tuning never touches test.
    ds = FashionMNIST(root=root, train=split != "test", download=False)
    x = ds.data.unsqueeze(1).float().div_(255).sub_(0.2860).div_(0.3530)
    y = ds.targets.long()
    rng = np.random.default_rng(cfg["split_seed"])
    tasks = []
    for t in range(num_tasks):
        fit, val, test = [], [], []
        for c in range(t*k, (t+1)*k):
            idx = np.flatnonzero(y.numpy() == c)
            if split == "test":
                test.extend(idx)
            else:
                idx = rng.permutation(idx)
                n_val = int(len(idx)*cfg["val_fraction"])
                val.extend(idx[:n_val])
                n_fit = cfg["train_per_class"]
                if n_fit > len(idx)-n_val:
                    raise ValueError("train_per_class exceeds remaining examples")
                fit.extend(idx[n_val:n_val+n_fit])
        def subset(idx):
            idx = torch.tensor(idx, dtype=torch.long)
            return TensorDataset(x[idx], y[idx])
        tasks.append(subset(test) if split == "test" else
                     {"train": subset(fit), "val": subset(val)})
    return tasks

def task_loader(dataset, batch_size, shuffle=False, seed=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)
