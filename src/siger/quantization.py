"""Scale-aware residual quantization and catalog-level magnitude discretization."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config


class Decomposition(NamedTuple):
    latent: Tensor
    codes: Tensor
    scales: Tensor
    residuals: Tensor
    loss: Tensor


def select(v: Tensor, book: Tensor, scaled: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """Equations 1 and 4. Score [items, codewords] without an [N,K,D] tensor."""
    dot = v @ book.T
    norm_sq = book.square().sum(-1)
    if scaled:
        # Projection gain is squared. A negative coefficient can win.
        valid = norm_sq > 0
        denom = norm_sq.masked_fill(~valid, 1)
        gain = (dot.square() / denom).masked_fill(~valid, -torch.inf)
        index = gain.argmax(-1)
        coeff = dot.gather(1, index[:, None]).squeeze(1) / denom[index]
    else:
        index = (norm_sq - 2 * dot).argmin(-1)
        coeff = torch.ones_like(dot[:, 0])
    return index, coeff, book[index] * coeff[:, None]


class Tokenizer(nn.Module):
    """MLP encoder and decoder with one trainable codebook per residual level."""

    def __init__(self, dim: int, cfg: Config, scaled: bool = True):
        super().__init__()
        self.cfg, self.scaled = cfg, scaled
        self.encoder = nn.Sequential(
            nn.Linear(dim, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.latent)
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, dim)
        )
        self.books = nn.Parameter(
            torch.randn(cfg.levels, cfg.codewords, cfg.latent) / cfg.latent**0.5
        )

    def decompose(self, r: Tensor) -> Decomposition:
        v = r
        codes, scales, residuals, pieces = [], [], [], []
        loss = r.new_zeros(())
        for book in self.books:
            # Isolate the codebook branch from encoder updates (Eq. 5).
            idx, coeff, part = select(v.detach(), book, self.scaled)
            code_loss = (v.detach() - part).square().sum(-1)
            commitment = (v - part.detach()).square().sum(-1)
            loss = loss + (code_loss + self.cfg.beta * commitment).mean()
            v = v - part.detach()
            residuals.append(v)
            pieces.append(part)
            codes.append(idx)
            scales.append(coeff)
        quantized = torch.stack(pieces, 1).sum(1)
        return Decomposition(
            quantized,
            torch.stack(codes, 1),
            torch.stack(scales, 1),
            torch.stack(residuals, 1),
            loss,
        )

    def forward(self, features: Tensor) -> Tensor:
        r = self.encoder(features)
        out = self.decompose(r)
        straight_through = r + (out.latent - r).detach()
        error = (self.decoder(straight_through) - features).square().sum(-1).mean()
        return error + out.loss

    def compose(self, codes: Tensor, coefficients: Tensor) -> Tensor:
        """Recover the latent sum with either exact scales or decoded bin means."""
        levels = torch.arange(self.cfg.levels, device=codes.device)
        return (self.books[levels, codes] * coefficients.unsqueeze(-1)).sum(1)


def bucketize(scales: Tensor, cuts: Tensor) -> Tensor:
    """Eq. 6 includes every threshold equal to the coefficient."""
    return torch.searchsorted(
        cuts.contiguous(), scales.T.contiguous(), right=True
    ).T.contiguous()


def fit_bins(scales: Tensor, count: int) -> tuple[Tensor, Tensor, Tensor]:
    """Return [L,B-1] boundaries, [L,B] representatives and [N,L] assignments."""
    if count < 2 or not scales.size(0) or not torch.isfinite(scales).all():
        raise ValueError("need finite coefficients and at least two bins")
    grid = torch.arange(1, count, device=scales.device, dtype=scales.dtype) / count
    cuts = torch.quantile(scales, grid, dim=0).T.contiguous()
    bins = bucketize(scales, cuts)
    sums = scales.new_zeros(scales.shape[1], count)
    sums.scatter_add_(1, bins.T, scales.T)
    counts = torch.zeros_like(sums).scatter_add_(1, bins.T, torch.ones_like(scales.T))
    # Ties can create empty intervals. Define a finite fallback for inspection.
    centers = (torch.arange(count, device=scales.device, dtype=scales.dtype) + 0.5) / count
    fallback = torch.quantile(scales, centers, dim=0).T
    means = torch.where(counts > 0, sums / counts.clamp_min(1), fallback)
    return cuts, means, bins


def collision_rate(raw: Tensor) -> float:
    return 1 - torch.unique(raw, dim=0).size(0) / raw.size(0)


def identifiers(codes: Tensor, bins: Tensor, count: int) -> tuple[Tensor, int]:
    """Append an ordinal within each identical semantic prefix in sorted catalog order."""
    if not 0 <= count <= codes.size(1) or codes.shape != bins.shape:
        raise ValueError("invalid magnitude token count or tensor shape")
    raw = torch.cat([codes, bins[:, :count]], -1)
    used = {}
    suffix = []
    for row in raw.tolist():
        key = tuple(row)
        ordinal = used.get(key, 0)
        suffix.append(ordinal)
        used[key] = ordinal + 1
    return torch.cat([raw, raw.new_tensor(suffix)[:, None]], 1), max(used.values())


@torch.inference_mode()
def catalog(model: Tokenizer, features: Tensor) -> dict:
    """Freeze assignments after tokenizer training and report pre-suffix diagnostics."""
    model.eval()
    cfg = model.cfg
    x = model.encoder(features)
    out = model.decompose(x)
    cuts, means, bins = fit_bins(out.scales, cfg.bins)
    recovered = means.gather(1, bins.T).T
    decoded = model.compose(out.codes, recovered)
    levels = torch.arange(cfg.levels)
    selected = model.books[levels, out.codes]
    dot = (selected * out.residuals).sum(-1)
    report = {
        "items": len(features),
        "usage": [len(torch.unique(col)) for col in out.codes.T],
        "collision_by_magnitude_count": [
            collision_rate(torch.cat([out.codes, bins[:, :n]], 1))
            for n in range(cfg.levels + 1)
        ],
        "max_abs_residual_dot": dot.abs().amax(0).tolist(),
        "scale_rmse": (out.scales - recovered).square().mean(0).sqrt().tolist(),
        "continuous_mse": F.mse_loss(model.decoder(out.latent), features).item(),
        "discrete_mse": F.mse_loss(model.decoder(decoded), features).item(),
    }
    return dict(
        codes=out.codes, scales=out.scales, bins=bins, cuts=cuts, means=means, report=report
    )
