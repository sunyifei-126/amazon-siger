# SIGER · Generative recommendation in PyTorch

[English](README.md) · [简体中文](README.zh-CN.md) · [Method](docs/method.md) · [arXiv:2612.36146](https://arxiv.org/abs/2612.36146)

SIGER represents each product with a sequence of directions and their signed projection coefficients. A Transformer reads the identifiers of past items and generates the next one. This project implements the two-stage method in [Scale-aware Identifiers for Generative Recommendation](https://arxiv.org/abs/2612.36146) by Peiyao Xiao et al.

## What's included

- **SRQ-VAE** learns directions at successive residual levels. A fixed-unit RQ baseline uses the same autoencoder.
- **Magnitude tokens** discretize each level's coefficients with catalog quantiles. Switch the number of tokens without retraining the tokenizer.
- **Next-item retrieval** uses a causal decoder and a catalog prefix tree. Every returned identifier maps to exactly one product.
- **Catalog explorer** shows collisions, bin occupancy and coefficient ranges in a standalone HTML file.
- **Data and evaluation** include synthetic sequences, an Amazon Reviews 2023 adapter, saved checkpoints, Recall and NDCG at 3, 5 and 10.

## Run on CPU

From the repository root with Python 3.11 or newer, run the following commands. The synthetic example needs no downloaded weights or datasets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
siger generate --out runs/demo
siger tokenize --items runs/demo/items.jsonl --config configs/small.json --out runs/srq.pt
siger train --tokenizer runs/srq.pt --events runs/demo/events.jsonl --out runs/model.pt
siger evaluate --model runs/model.pt --events runs/demo/events.jsonl
siger predict --model runs/model.pt --input examples/request.jsonl --top-k 3
python examples/inspect_item.py runs/srq.pt p02
siger explore --tokenizer runs/srq.pt --out runs/catalog.html
```

Open `runs/catalog.html` in a browser. Select **+0 bins**, expand a shared ID and compare the coefficients. Switch to **+2 bins** to see which products now have distinct IDs. The suffix disambiguates products that remain tied.

For the [example history](examples/request.jsonl) `p00 → p01 → p02`, this run returned the following top three.

| Rank | Item | Directions | Bins | Suffix | Log score |
| ---: | --- | --- | --- | ---: | ---: |
| 1 | p03 | 3, 5 | 2, 3 | 0 | −1.9461 |
| 2 | p01 | 3, 0 | 2, 2 | 0 | −2.3029 |
| 3 | p04 | 3, 2 | 2, 1 | 0 | −2.3312 |

Prediction emits JSONL. Each row keeps the request ID and a list of results containing `item`, `tokens` and `log_score`. The log score sums conditional log probabilities across all positions, including the suffix. Larger scores rank higher. A product may recur because the next interaction can repeat a past item. The second request demonstrates an empty history.

```python
from pathlib import Path
from siger.engine import Retriever

engine = Retriever(Path("runs/model.pt"))
for row in engine.predict(Path("examples/request.jsonl"), beam=30, k=3):
    print(row["request"], row["results"][0])
```

## Does a more precise ID improve ranking?

The run below held the SRQ tokenizer fixed and changed the number of appended magnitude tokens. The RQ comparison used a separate tokenizer. Token counts include one ordinal suffix. Collision is the share of excess catalog rows **before** that suffix.

| Variant | Tokens | Collision | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RQ | 3 | 52.08% | 0.6563 | 0.3794 | 0.9063 | 0.4622 |
| SRQ · 0 bins appended | 3 | 33.33% | 0.4688 | 0.3057 | 0.8646 | 0.4355 |
| SRQ · 1 bin appended | 4 | 25.00% | 0.5208 | 0.2910 | 0.8125 | 0.3860 |
| SIGER · 2 bins appended | 5 | 8.33% | 0.4688 | 0.2633 | 0.8021 | 0.3731 |

Two extra tokens increased the number of distinct SRQ identifiers from 32 to 44 out of 48 products. Recall@10 fell from 0.8646 to 0.8021. The shorter RQ baseline ranked best here. Catalog separation and prediction accuracy measure different properties. The comparison also changes the size of the suffix vocabulary and the number of decoding steps.

This is a single synthetic run with Python 3.12, PyTorch 2.15 on CPU and seed 25. The generator builds 96 cyclic sessions with occasional random jumps. Each contributes nine training pairs, one validation target and one test target. All variants used 200 tokenizer updates, six recommender epochs, [the small configuration](configs/small.json) and beam width 30. Validation selected epoch six for all four runs.

To reproduce the three comparisons after the main run, use these commands.

```bash
for m in 0 1; do
  siger train --tokenizer runs/srq.pt --magnitudes "$m" --events runs/demo/events.jsonl --out "runs/srq-$m.pt"
  siger evaluate --model "runs/srq-$m.pt" --events runs/demo/events.jsonl
done
siger tokenize --rq --items runs/demo/items.jsonl --out runs/rq.pt
siger train --tokenizer runs/rq.pt --events runs/demo/events.jsonl --out runs/baseline.pt
siger evaluate --model runs/baseline.pt --events runs/demo/events.jsonl
```

## Try another catalog

Pass a fixed-width vector per product and timestamped interactions. The [data contract](docs/data.md) includes sample JSONL, split boundaries and the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) conversion commands. The CLI fits quantiles on the input catalog. Keep evaluation-only products and information unavailable at fitting time out of that catalog.

## Follow the implementation

1. [Projection, quantization and bins](src/siger/quantization.py) implement equations 1 and 4–7.
2. [Encoder and causal decoder](src/siger/model.py) implement equation 8. [Prefix search](src/siger/search.py) prunes invalid identifiers after computing full-vocabulary log probabilities.
3. [Training and evaluation](src/siger/engine.py) select the lowest validation negative log likelihood and package the catalog with the generator.
4. [Tests](tests/test_retrieval.py) compare exhaustive beam search against teacher-forced sequence scores. [Method notes](docs/method.md) describe the gradient paths and modeling choices.

```bash
python -m pip install -e '.[dev]'
ruff check src examples tests
python -m pytest -q
python -m build
```

## Scope

The project covers the two-stage SRQ-VAE and Transformer pipeline. It accepts precomputed vectors and includes a lightweight title-vector adapter. The full Amazon benchmarks, unified optimization, language-model post-training and multi-GPU experiments are outside this run. The dataset adapter was checked on an artificial fixture. The numbers above describe only the generated data.

[MIT license](LICENSE) · [Citation](CITATION.cff)
