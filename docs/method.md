# From a vector to a valid product

[Paper, v1](https://arxiv.org/html/2612.36146v1) · [English](../README.md) · [简体中文](../README.zh-CN.md)

## A signed projection

Suppose a residual is `[-6, 1]` and the codebook contains `[2, 0]` and `[0, 3]`. The projection coefficients are −3 and 1/3. The first direction removes 36 units of squared length, the second removes one. Selecting the first gives the new residual `[0, 1]`. Taking the largest positive dot product would miss that direction.

For a nonzero codeword $e$ and residual $v$, the coefficient and squared error are

$$
\lambda = \frac{v^\top e}{e^\top e},\qquad
\|v-\lambda e\|^2 = \|v\|^2 - \frac{(v^\top e)^2}{e^\top e}.
$$

[select](../src/siger/quantization.py) maximizes the last term of the subtraction in equation 4. It uses a matrix of N by K scores. A zero codeword is excluded when a nonzero choice exists. An entirely zero codebook returns a zero update. With `--rq` the method minimizes ordinary squared distance and uses a unit coefficient (equation 1).

The next residual is orthogonal to the **current** selected direction. Later updates can reintroduce components along earlier directions. [The numerical tests](../tests/test_quantization.py) check each step at the time it happens.

## Stage 1 · Learn the catalog

1. A two-layer GELU encoder maps item features to latent vectors. For initialization, draw nonzero residuals from up to the first 4,096 sorted catalog items at each level. If too few remain, keep random values in the other rows.
2. Apply the selection and subtraction recursively. For the codebook loss, hold the residual fixed and differentiate the projected vector through its selected codeword. For the commitment loss, detach the projected vector. Subtract a detached projection before the next level. These are explicit gradient choices for equation 5.
3. Sum the projected vectors for reconstruction. `r + (quantized - r).detach()` preserves the quantized forward value and lets the decoder's reconstruction error update the encoder. Sum squared errors over feature dimensions, average over products and add all level losses.
4. Freeze the tokenizer. Group coefficients by **level** across the catalog. For B bins, use linear quantiles at fractions 1/B through (B−1)/B. Each coefficient's bin equals the number of boundaries less than or equal to it (equation 6). Repeated cuts may produce empty bins. Occupied bins decode to sample means. An empty one receives a finite midpoint quantile for inspection and has no training assignments.

The tokenizer checkpoint saves the model, sorted names, directions, signed coefficients, cuts, assignments, bin means and diagnostics. `examples/inspect_item.py` compares the exact and discretized latent sums. `siger explore` works without the input vectors.

## An address for each product

For L levels and M retained magnitude positions, the identifier contains all L direction indices followed by the first M bin indices. Full SIGER uses M=L (equation 7). The project uses zero-based indices. An extra column handles collisions, consistent with the token counts in Appendix A, Table 4. Its specific ordering is an engineering choice.

| Product | Directions | Bins | Identifier with M=0 | Identifier with M=2 |
| --- | --- | --- | --- | --- |
| A | 2 5 | 1 0 | 2 5 **0** | 2 5 1 0 **0** |
| B | 2 5 | 3 1 | 2 5 **1** | 2 5 3 1 **0** |
| C | 2 5 | 3 1 | 2 5 **2** | 2 5 3 1 **1** |

For every identical prefix, number the products from zero in sorted ID order. This ordinal is predicted like any other token. Report collision as `1 − distinct prefixes / catalog size` before appending it. A catalog change can alter both quantiles and ordinals. Rebuild the generator with the corresponding frozen assignments when changing the catalog.

## Stage 2 · Predict the next identifier

With batch size N, history length T and identifier length P=L+M+1, [pack](../src/siger/data.py) returns `[N,T,P]`. Padding uses −1 to distinguish it from genuine code 0. The [generator](../src/siger/model.py) assigns a disjoint embedding range to each column and flattens to `[N,T×P]`. It prepends a start marker, so the encoder always sees at least one valid position.

The decoder consumes the start marker followed by the target shifted right. A triangular mask blocks future tokens. Separate linear classifiers have K outputs for a direction, B for a magnitude and the maximum collision multiplicity for the suffix. The negative log likelihood sums position-wise cross entropy and averages over examples. Training and validation use the same objective.

[Beam search](../src/siger/search.py) encodes each history once and batches live prefixes. At every step compute log-softmax over the entire position vocabulary, then retain valid edges of the catalog trie. Normalizing only after filtering would change comparisons between parents with different child sets. Each surviving leaf identifies one product. Beam width at least the catalog size allows exhaustive scoring. The default of 30 is approximate on larger catalogs.

## Practical configuration

| Setting | Small | Three-level |
| --- | ---: | ---: |
| Levels / codewords per level / bins | 2 / 8 / 4 | 3 / 256 / 32 |
| Latent dimension | 12 | 64 |
| Maximum history items | 8 | 20 |
| Model width / heads | 32 / 4 | 128 / 4 |
| Encoder layers / decoder layers | 1 / 1 | 4 / 4 |
| Feed-forward width | 96 | 1,024 |
| Dropout | 0.10 | 0.15 |

The paper's Appendix A.1 lists width 128 and six heads for the two-stage model. PyTorch's standard multi-head attention divides width equally among heads, so the larger preset uses four. The presets use Adam for the tokenizer and AdamW with weight decay 0.0001 for the generator, learning rate 0.001, commitment coefficient 0.25 and a gradient norm cap of 5. Tokenizer batches contain the full catalog up to 256 items or a random sample of 256 with replacement. The generator uses batches of 32 examples. These CPU defaults and training budgets differ from the full paper setup. Checkpoints support inference and inspection. Optimizer state is omitted.

The experiment focuses on hard two-stage identifiers. Section 4.3's soft assignments and later policy optimization require different objectives and are outside this implementation.
