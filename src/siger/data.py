"""Catalog features, per-user chronological next-item splits and packed histories."""

import gzip
import json
import math
import random
import re
import zlib
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F


def read_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("expected a JSON object")
                yield obj
            except ValueError as exc:
                raise ValueError(f"{path.name}, line {line_no}: {exc}") from exc


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=dest)


def key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IDs must be nonempty strings")
    return value


def read_catalog(path: Path):
    items = {}
    for row in read_jsonl(path):
        name = key(row["item"])
        if name in items:
            raise ValueError(f"duplicate item {name}")
        x = row["features"]
        if (
            not isinstance(x, list)
            or not x
            or not all(type(v) in (float, int) and math.isfinite(v) for v in x)
        ):
            raise ValueError(f"invalid feature vector for {name}")
        items[name] = x
    if len(items) < 2 or len({len(x) for x in items.values()}) != 1:
        raise ValueError("need at least two items with equal feature widths")
    names = sorted(items)
    features = torch.tensor([items[n] for n in names], dtype=torch.float32)
    if not torch.isfinite(features).all():
        raise ValueError("features must be finite float32 values")
    return names, features


def split_events(path: Path, names: list[str], history: int):
    """Hold out the final two events of each user. Never order tied events arbitrarily."""
    lookup = {n: i for i, n in enumerate(names)}
    by_user = defaultdict(list)
    for row in read_jsonl(path):
        user, item, ts = key(row["user"]), key(row["item"]), row["time"]
        if type(ts) is not int or ts < 0 or item not in lookup:
            raise ValueError("unknown item or invalid timestamp")
        by_user[user].append((ts, lookup[item]))
    parts = {part: [] for part in ("train", "valid", "test")}
    for events in by_user.values():
        events.sort()
        if len({ts for ts, _ in events}) != len(events):
            raise ValueError("ambiguous timestamp within user")
        if len(events) < 4:
            raise ValueError("each user needs four or more interactions")
        sequence = [i for _, i in events]
        for j in range(1, len(sequence)):
            split = (
                "test"
                if j == len(sequence) - 1
                else "valid"
                if j == len(sequence) - 2
                else "train"
            )
            parts[split].append((sequence[max(0, j - history) : j], sequence[j]))
    if not parts["train"]:
        raise ValueError("empty interaction data")
    return parts


def requests(path: Path, names: list[str], history: int):
    lookup = {n: i for i, n in enumerate(names)}
    rows = {}
    for row in read_jsonl(path):
        request = key(row["request"])
        items = row["history"]
        if request in rows or not isinstance(items, list):
            raise ValueError("duplicate request or invalid history")
        if any(key(i) not in lookup for i in items):
            raise ValueError("history contains an item outside the checkpoint catalog")
        rows[request] = [lookup[i] for i in items[-history:]]
    if not rows:
        raise ValueError("no requests")
    return rows


def pack(histories, ids):
    """IDs are zero-based. Pad only after gathering the actual catalog rows."""
    if not histories:
        raise ValueError("empty batch")
    width = max(map(len, histories))
    batch = ids.new_full((len(histories), width, ids.size(1)), -1)
    for i, h in enumerate(histories):
        if h:
            batch[i, : len(h)] = ids[h]
    return batch


def generate(out: Path, users=96, seed=25):
    """Six toy collections of eight products with cyclic transitions and random jumps."""
    if users < 1:
        raise ValueError("users must be positive")
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(6, 16, generator=g)
    styles = torch.randn(8, 16, generator=g)
    vectors = (
        base.repeat_interleave(8, 0)
        + 0.6 * styles.repeat(6, 1)
        + 0.1 * torch.randn(48, 16, generator=g)
    )
    vectors = F.normalize(vectors, dim=-1)
    write_jsonl(
        out / "items.jsonl",
        ({"item": f"p{i:02d}", "features": x.tolist()} for i, x in enumerate(vectors)),
    )
    events = []
    for user in range(users):
        group, style = rng.randrange(6), rng.randrange(8)
        for t in range(12):
            item = f"p{8 * group + style:02d}"
            events.append(dict(user=f"s{user}", time=1000 + t * 60, item=item))
            style = (style + 1) % 8 if rng.random() < 0.85 else rng.randrange(8)
            if rng.random() < 0.1:
                group = rng.randrange(6)
    write_jsonl(out / "events.jsonl", events)
    return {"items": 48, "events": len(events), "users": users}


def title_vector(title: str, width: int):
    """Sparse word-count proxy for local examples. External dense vectors also work."""
    vector = [0.0] * width
    for word in re.findall(r"\w+", title.casefold()):
        vector[zlib.crc32(word.encode("utf-8")) % width] += 1
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else None


def amazon(reviews: Path, metadata: Path, out: Path, limit=50000, width=128):
    """Convert a bounded review prefix plus a streaming metadata scan, locally."""
    if width < 1 or limit < 4:
        raise ValueError("need positive width and at least four records")
    by_user = defaultdict(list)
    wanted = set()
    for row in islice(read_jsonl(reviews), limit):
        item, user, ts = key(row["parent_asin"]), key(row["user_id"]), row["timestamp"]
        if type(ts) is not int or ts < 0:
            raise ValueError("invalid review timestamp")
        by_user[user].append((ts, item))
        wanted.add(item)
    vectors = {}
    for row in read_jsonl(metadata):
        item = row.get("parent_asin")
        title = row.get("title")
        if item in wanted and item not in vectors and isinstance(title, str):
            x = title_vector(title, width)
            if x is not None:
                vectors[item] = x
        if len(vectors) == len(wanted):
            break
    events, used = [], set()
    users = tied = 0
    for interactions in by_user.values():
        grouped = defaultdict(set)
        for ts, item in interactions:
            if item in vectors:
                grouped[ts].add(item)
        tied += sum(len(group) > 1 for group in grouped.values())
        seq = [
            (ts, next(iter(group))) for ts, group in sorted(grouped.items()) if len(group) == 1
        ]
        if len(seq) < 4:
            continue
        for ts, item in seq:
            events.append(dict(user=f"s{users}", time=ts, item=item))
            used.add(item)
        users += 1
    if len(used) < 2:
        raise ValueError("insufficient eligible items or users, try a larger --limit")
    write_jsonl(out / "events.jsonl", events)
    write_jsonl(
        out / "items.jsonl",
        ({"item": item, "features": vectors[item]} for item in sorted(used)),
    )
    return dict(items=len(used), users=users, events=len(events), ambiguous_times=tied)
