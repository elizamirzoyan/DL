"""Download the official Fashion-MNIST train/test splits (not committed)."""
import argparse
from pathlib import Path
import yaml
from torchvision.datasets import FashionMNIST

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = cfg["data"]["root"]
    # Official project's GitHub mirror also supports HTTPS.
    FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        *FashionMNIST.mirrors,
    ]
    for train in (True, False):
        FashionMNIST(root=root, train=train, download=True)
    print(f"Fashion-MNIST ready in {root}")

if __name__ == "__main__":
    main()
