"""Constrained beam decoding with exact prefix membership."""

from collections import defaultdict

import torch
from torch import Tensor

from .model import Generator


class CatalogIndex:
    def __init__(self, identifiers: Tensor):
        self.children = defaultdict(set)
        self.items = {}
        for item, row in enumerate(identifiers.tolist()):
            key = tuple(row)
            if key in self.items:
                raise ValueError("identifiers must be unique after the suffix")
            self.items[key] = item
            for i, token in enumerate(key):
                self.children[key[:i]].add(token)
        self.children = {p: sorted(values) for p, values in self.children.items()}

    @torch.inference_mode()
    def search(self, model: Generator, histories: Tensor, beam: int, k: int):
        """Encode once. Batch all live hypotheses from all requests at each step."""
        if k < 1 or beam < min(k, len(self.items)):
            raise ValueError("beam must cover the requested top k")
        model.eval()
        memory, mask = model.encode(histories)
        beams = [[((), 0.0)] for _ in range(len(histories))]
        for head in model.outputs:
            paths = [(b, p, s) for b, entries in enumerate(beams) for p, s in entries]
            owner = histories.new_tensor([b for b, _, _ in paths])
            prefixes = histories.new_tensor([p for _, p, _ in paths])
            hidden = model.decode(memory[owner], mask[owner], prefixes)[:, -1]
            # Normalize over the full position vocabulary before excluding invalid edges.
            logprob = head(hidden).log_softmax(-1).tolist()
            expanded = [[] for _ in beams]
            for (b, p, s), row in zip(paths, logprob, strict=True):
                for token in self.children[p]:
                    expanded[b].append((p + (token,), s + row[token]))
            beams = [
                sorted(candidates, key=lambda e: (-e[1], e[0]))[:beam]
                for candidates in expanded
            ]
        return [[(self.items[p], s) for p, s in entries[:k]] for entries in beams]
