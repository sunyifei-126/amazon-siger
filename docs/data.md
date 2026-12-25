# Data contracts and evaluation

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Method](method.md)

## Catalog and interactions

Use one JSON object per line. The filenames below match the examples. Plain JSONL and files ending in `.gz` are accepted. Each ID is a nonempty string.

`items.jsonl` has a unique `item` key and a dense `features` vector of finite numbers. Every vector uses the same dimensions in the same order. Use frozen semantic vectors from product metadata known at training time. The CLI requires at least two items and sorts them lexicographically by ID.

```json
{"item":"book","features":[1.0,0.0,0.0]}
{"item":"cover","features":[0.8,0.2,0.0]}
{"item":"pen","features":[0.0,0.2,0.8]}
{"item":"paper","features":[0.0,0.4,0.6]}
```

`events.jsonl` contains one interaction per row with an integer `time`. Only ordering matters. Keep timestamps in a consistent unit and use a stable pseudonymous user key.

```json
{"user":"u1","item":"book","time":10}
{"user":"u1","item":"cover","time":15}
{"user":"u1","item":"paper","time":23}
{"user":"u1","item":"pen","time":27}
```

The loader sorts each user independently and rejects ties, unknown items and users with fewer than four events. Here the one training pair predicts cover from book. Validation predicts paper from book and cover. Test predicts pen after the first three events. Longer histories contribute all training prefixes up to the same holdouts. A prefix retains only the most recent configured number of **whole** items.

This is a per-user leave-two-out benchmark. It allows overlapping calendar periods across users. The tokenizer sees the static input catalog, including metadata of items that may first be interacted with in the holdouts. It never uses interaction labels. This setup assumes all those products are available up front. It does not simulate future catalog arrivals.

## Prediction

Each input request has a distinct `request` and an ordered list of known items. Use an empty list for cold start. Unknown IDs are rejected. The [bundled example](../examples/request.jsonl) uses the generated catalog.

```json
{"request":"q1","history":["book","cover"]}
{"request":"q2","history":[]}
```

`siger predict --model runs/model.pt --input examples/request.jsonl --out runs/scores.jsonl` writes one response per request. The generator checkpoint includes item names and IDs, so inference needs no separate tokenizer file. Log scores are sums over tokens and are useful for ranking candidates within the same request and checkpoint. They do not represent calibrated engagement probabilities. Use a beam at least as large as the requested list, capped by the catalog size.

## Amazon Reviews 2023

Get matching category review and product metadata files from the [dataset site](https://amazon-reviews-2023.github.io/) under its terms. See the [field descriptions](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) and cite [Hou et al., Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952) when using the data. Adjust the local filenames as needed.

```bash
siger amazon --reviews All_Beauty.jsonl.gz --metadata meta_All_Beauty.jsonl.gz --out runs/reviews --limit 50000
siger tokenize --items runs/reviews/items.jsonl --config configs/three-level.json --out runs/review-tok.pt
siger train --tokenizer runs/review-tok.pt --events runs/reviews/events.jsonl --out runs/review-model.pt
siger evaluate --model runs/review-model.pt --events runs/reviews/events.jsonl
```

The converter reads the first `--limit` review records, takes `parent_asin` as item ID and groups by `user_id` with integer `timestamp`. It scans metadata for matching titles. It discards records without usable titles, collapses identical item events at the same timestamp, discards timestamps with conflicting items and requires at least four remaining interactions. It replaces user keys with local sequential IDs. Review text and names are not exported. Keep processed data, generated reports and checkpoints local.

The adapter counts lowercased title words into `--width` columns (default 128) using a deterministic CRC32 index modulo width, then L2-normalizes the result. This is a lightweight feature proxy. Using the paper's semantic encoder requires supplying its precomputed vectors through `items.jsonl`. Prefix sampling can skew which users and items survive. The resulting catalog is selected retrospectively and rating values are ignored. The adapter models next review activity. It is intended for small in-memory experiments, not an exact recreation of the paper's benchmark splits.

## Metrics

For a single held-out target per user, Recall@k is the share with that target in the first k results. NDCG@k contributes `1/log2(rank+1)` for a hit at one-based rank and zero for a miss. The denominator is every test user. Ties break lexicographically by full token sequence. No negatives are sampled at evaluation and repeated products stay eligible.
