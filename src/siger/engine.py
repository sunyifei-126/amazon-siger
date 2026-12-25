"""Train two independent stages, then retrieve or evaluate with a frozen catalog."""

import math
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .data import pack, read_catalog, requests, split_events
from .model import Generator
from .quantization import Tokenizer, catalog, identifiers, select
from .search import CatalogIndex


def save(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(data, temp)
    temp.replace(path)


def checkpoint(path, stage):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["version"] != 1 or data["stage"] != stage:
        raise ValueError(f"expected a {stage} checkpoint, version 1")
    return data


def update(model, loss, optimizer):
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def seed_books(model, features):
    """Seed both baselines from the same pool of nonzero training residuals."""
    v = model.encoder(features)
    for book in model.books:
        pool = v[v.norm(dim=1) > 1e-6]
        n = min(len(pool), len(book))
        if n:
            book[:n] = pool[torch.randperm(len(pool))[:n]]
        _, _, part = select(v, book, model.scaled)
        v = v - part


def tokenize(items: Path, path: Path, cfg: Config, steps=200, scaled=True):
    if steps < 1:
        raise ValueError("steps must be positive")
    names, features = read_catalog(items)
    torch.manual_seed(cfg.seed)
    model = Tokenizer(features.size(1), cfg, scaled)
    seed_books(model, features[:4096])
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x = features if len(features) <= 256 else features[torch.randint(len(features), (256,))]
        loss = model(x)
        update(model, loss, optim)
    data = catalog(model, features)
    save(
        dict(
            version=1,
            stage="tokenizer",
            config=asdict(cfg),
            scaled=scaled,
            steps=steps,
            names=names,
            dim=features.size(1),
            state=model.state_dict(),
            **data,
        ),
        path,
    )
    return data["report"]


def batches(samples, size):
    for i in range(0, len(samples), size):
        yield samples[i : i + size]


def inputs(rows, ids):
    histories, targets = zip(*rows, strict=True)
    return pack(histories, ids), ids[list(targets)]


@torch.inference_mode()
def validation(model, rows, ids):
    model.eval()
    total = 0.0
    for batch in batches(rows, 64):
        total += model.loss(*inputs(batch, ids)).item() * len(batch)
    value = total / len(rows)
    if not math.isfinite(value):
        raise ValueError("nonfinite validation loss")
    return value


def train(tokenizer: Path, events: Path, path: Path, epochs=6, magnitudes=None):
    if epochs < 1 or tokenizer.resolve() == path.resolve():
        raise ValueError("use positive epochs and a separate model path")
    state = checkpoint(tokenizer, "tokenizer")
    cfg = Config(**state["config"])
    count = magnitudes
    if count is None:
        count = cfg.levels if state["scaled"] else 0
    if not state["scaled"] and count:
        raise ValueError("RQ only supports zero magnitude tokens")
    ids, suffix = identifiers(state["codes"], state["bins"], count)
    sizes = [cfg.codewords] * cfg.levels + [cfg.bins] * count + [suffix]
    parts = split_events(events, state["names"], cfg.history)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model = Generator(cfg, sizes)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    records = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(parts["train"])
        total = 0.0
        for batch in batches(parts["train"], 32):
            loss = model.loss(*inputs(batch, ids))
            update(model, loss, optim)
            total += loss.item() * len(batch)
        val = validation(model, parts["valid"], ids)
        record = dict(
            epoch=epoch, train_nll=total / len(parts["train"]), valid_nll=val, saved=val < best
        )
        if val < best:
            best = val
            save(
                dict(
                    version=1,
                    stage="generator",
                    state=model.state_dict(),
                    epoch=epoch,
                    config=state["config"],
                    scaled=state["scaled"],
                    magnitudes=count,
                    sizes=sizes,
                    names=state["names"],
                    ids=ids,
                    valid_nll=val,
                ),
                path,
            )
        records.append(record)
    return records


class Retriever:
    def __init__(self, path: Path):
        state = checkpoint(path, "generator")
        self.cfg = Config(**state["config"])
        self.model = Generator(self.cfg, state["sizes"])
        self.model.load_state_dict(state["state"])
        self.model.eval()
        self.epoch = state["epoch"]
        self.names, self.ids = state["names"], state["ids"]
        self.index = CatalogIndex(self.ids)

    def retrieve(self, histories, beam=30, k=10):
        for chunk in batches(histories, 8):
            yield from self.index.search(self.model, pack(chunk, self.ids), beam, k)

    def predict(self, source: Path, beam=30, k=5):
        rows = requests(source, self.names, self.cfg.history)
        rankings = self.retrieve(list(rows.values()), beam, k)
        for request, hits in zip(rows, rankings, strict=True):
            yield {
                "request": request,
                "results": [
                    {"item": self.names[i], "tokens": self.ids[i].tolist(), "log_score": score}
                    for i, score in hits
                ],
            }

    def evaluate(self, events: Path, beam=30):
        data = split_events(events, self.names, self.cfg.history)
        histories, truth = zip(*data["test"], strict=True)
        rankings = self.retrieve(histories, beam, 10)
        ranks = []
        for target, hits in zip(truth, rankings, strict=True):
            rank = next((j for j, (i, _) in enumerate(hits, 1) if i == target), None)
            ranks.append(rank)
        return {
            "epoch": self.epoch,
            "beam": beam,
            "queries": len(truth),
            "metrics": ranking_metrics(ranks),
        }


def ranking_metrics(ranks):
    if not ranks:
        raise ValueError("no queries")
    result = {}
    for k in (3, 5, 10):
        hits = [r for r in ranks if r is not None and r <= k]
        result[f"recall@{k}"] = len(hits) / len(ranks)
        result[f"ndcg@{k}"] = sum(1 / math.log2(1 + r) for r in hits) / len(ranks)
    return result
