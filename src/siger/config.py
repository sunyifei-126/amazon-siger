from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    levels: int = 2
    codewords: int = 8
    bins: int = 4
    latent: int = 12
    hidden: int = 48
    beta: float = 0.25
    history: int = 8
    width: int = 32
    heads: int = 4
    layers: int = 1
    ff: int = 96
    dropout: float = 0.1
    seed: int = 25

    def __post_init__(self):
        for name in (
            "levels",
            "codewords",
            "bins",
            "latent",
            "hidden",
            "history",
            "width",
            "heads",
            "layers",
            "ff",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.bins < 2 or self.codewords < 2:
            raise ValueError("need at least two codewords and two bins")
        if not 0 <= self.dropout < 1 or not 0 <= self.beta < float("inf"):
            raise ValueError("invalid dropout or commitment coefficient")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("invalid random seed")
