"""Inspect one item's coefficients before and after quantile discretization."""

import sys

import torch

from siger import Config, Tokenizer
from siger.engine import checkpoint


def inspect(path, name):
    data = checkpoint(path, "tokenizer")
    model = Tokenizer(data["dim"], Config(**data["config"]), data["scaled"])
    model.load_state_dict(data["state"])
    row = data["names"].index(name)
    codes = data["codes"][row]
    scales = data["scales"][row]
    bins = data["bins"][row]
    means = data["means"][torch.arange(len(codes)), bins]
    print("level  code    scale   bin    decoded")
    for level, (i, a, b, m) in enumerate(zip(codes, scales, bins, means, strict=True), 1):
        print(f"{level:5d}{i:6d}{a:9.4f}{b:6d}{m:11.4f}")
    with torch.no_grad():
        delta = model.compose(codes[None], scales[None]) - model.compose(
            codes[None], means[None]
        )
    print(f"latent L2 change from binning = {delta.norm().item():.6f}")


if __name__ == "__main__":
    inspect(sys.argv[1], sys.argv[2])
