"""Encode flattened histories and predict one identifier from left to right."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config


class Generator(nn.Module):
    """Each identifier column has its own input token range and output vocabulary."""

    def __init__(self, cfg: Config, sizes: list[int]):
        super().__init__()
        self.cfg = cfg
        self.sizes = tuple(sizes)
        positions = len(sizes)
        # Global embedding indices 0 and 1 mean padding and start respectively.
        self.register_buffer("offsets", torch.tensor([2] + sizes[:-1]).cumsum(0))
        self.embedding = nn.Embedding(sum(sizes) + 2, cfg.width, padding_idx=0)
        self.source_position = nn.Embedding(cfg.history * positions + 1, cfg.width)
        self.target_position = nn.Embedding(positions, cfg.width)
        args = dict(
            d_model=cfg.width,
            nhead=cfg.heads,
            dim_feedforward=cfg.ff,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**args), cfg.layers, enable_nested_tensor=False
        )
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**args), cfg.layers)
        self.outputs = nn.ModuleList(nn.Linear(cfg.width, n) for n in sizes)

    def encode(self, histories: Tensor) -> tuple[Tensor, Tensor]:
        """Source [batch, items, positions] uses -1 for wholly padded items."""
        if histories.size(1) > self.cfg.history or histories.size(2) != len(self.sizes):
            raise ValueError("history dimensions do not match the checkpoint")
        padded = histories.eq(-1)
        idx = (histories + self.offsets).masked_fill(padded, 0).flatten(1)
        idx = F.pad(idx, (1, 0), value=1)
        mask = idx.eq(0)
        x = self.embedding(idx) + self.source_position(
            torch.arange(idx.size(1), device=idx.device)
        )
        return self.encoder(x, src_key_padding_mask=mask), mask

    def decode(self, memory: Tensor, mask: Tensor, prefix: Tensor) -> Tensor:
        """Position j sees BOS and only the first j target tokens."""
        count = prefix.size(1)
        if count >= len(self.sizes):
            raise ValueError("prefix already contains a full identifier")
        idx = F.pad(prefix + self.offsets[:count], (1, 0), value=1)
        pos = torch.arange(count + 1, device=idx.device)
        causal = pos[None, :] > pos[:, None]
        target = self.embedding(idx) + self.target_position(pos)
        return self.decoder(target, memory, tgt_mask=causal, memory_key_padding_mask=mask)

    def forward(self, histories: Tensor, targets: Tensor) -> list[Tensor]:
        memory, mask = self.encode(histories)
        hidden = self.decode(memory, mask, targets[:, :-1])
        return [head(hidden[:, j]) for j, head in enumerate(self.outputs)]

    def loss(self, histories: Tensor, targets: Tensor) -> Tensor:
        return sum(
            F.cross_entropy(scores, targets[:, j])
            for j, scores in enumerate(self(histories, targets))
        )
