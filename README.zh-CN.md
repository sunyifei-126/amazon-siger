# SIGER · Generative recommendation in PyTorch

[English](README.md) · [简体中文](README.zh-CN.md) · [Method](docs/method.md) · [arXiv:2612.36146](https://arxiv.org/abs/2612.36146)

给定用户最近交互过的商品，SIGER 逐个生成下一个商品的标识符。它记录每层选中了哪个方向，还记录沿这个方向需要走多远。项目实现了 Peiyao Xiao 等人的论文 [Scale-aware Identifiers for Generative Recommendation](https://arxiv.org/abs/2612.36146) 中的两阶段方法。

## 项目内有什么

- **商品编码**。SRQ-VAE 逐层分解商品向量，支持使用固定系数的 RQ 基线。
- **幅值分桶**。每层分别统计带符号的投影系数，按分位点离散化。可以复用同一编码器，改变追加的幅值 token 数量。
- **生成式召回**。Transformer 读取交互历史，通过前缀树限制束搜索，让每个输出都能映射到商品。
- **本地可视化**。在浏览器中查看哪些商品共用同一标识符，以及各层分桶的边界和数量。
- **数据与评估**。包含人工数据、Amazon Reviews 2023 转换、模型保存与加载，以及 Recall 和 NDCG 指标。

## 在 CPU 上运行

在项目根目录使用 Python 3.11 或更高版本。快速示例不需要另行下载数据集和模型权重。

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

打开 `runs/catalog.html`。先选择 **+0 bins**，展开一个包含多个商品的标识符，对比投影系数。再切换到 **+2 bins**，查看哪些商品已经可以区分。对于仍然冲突的标识符，系统会追加组内序号。

本次运行对[示例历史](examples/request.jsonl) `p00 → p01 → p02` 给出的前三个候选如下。

| 排名 | 商品 | 方向编号 | 幅值桶 | 组内序号 | 对数分数 |
| ---: | --- | --- | --- | ---: | ---: |
| 1 | p03 | 3, 5 | 2, 3 | 0 | −1.9461 |
| 2 | p01 | 3, 0 | 2, 2 | 0 | −2.3029 |
| 3 | p04 | 3, 2 | 2, 1 | 0 | −2.3312 |

预测按请求输出 JSONL。每个结果包含商品 `item`、完整标识符 `tokens` 和 `log_score`。分数是各位置条件概率的对数之和，包含组内序号，越大越靠前。允许用户再次交互已经看过的商品。第二条请求展示了空历史的处理方式。

```python
from pathlib import Path
from siger.engine import Retriever

engine = Retriever(Path("runs/model.pt"))
for row in engine.predict(Path("examples/request.jsonl"), beam=30, k=3):
    print(row["request"], row["results"][0])
```

## 商品编码更精确，召回就会更好吗？

下面三组 SRQ 实验共用一个编码器，仅改变追加的幅值 token 数。RQ 单独训练。长度包含最后的组内序号，冲突率在追加序号前计算。

| 配置 | 长度 | 冲突率 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RQ | 3 | 52.08% | 0.6563 | 0.3794 | 0.9063 | 0.4622 |
| SRQ · 不追加幅值 | 3 | 33.33% | 0.4688 | 0.3057 | 0.8646 | 0.4355 |
| SRQ · 追加 1 个幅值 | 4 | 25.00% | 0.5208 | 0.2910 | 0.8125 | 0.3860 |
| SIGER · 追加 2 个幅值 | 5 | 8.33% | 0.4688 | 0.2633 | 0.8021 | 0.3731 |

在 48 个商品中，追加两个幅值 token 让可区分的 SRQ 标识符从 32 个增加到 44 个。与此同时，Recall@10 从 0.8646 降至 0.8021。这次人工数据实验中，较短的 RQ 基线召回率最高。标识符能区分多少商品，与模型能否预测对下一件商品，是两个需要分别测量的问题。改变 token 数也会改变解码步数和末尾序号的词表大小。

本次实验使用 Python 3.12、PyTorch 2.15、CPU 和随机种子 25。生成器构造 96 条带随机跳转的循环序列，每条提供 9 个训练样本、1 个验证样本和 1 个测试样本。四组实验均使用[小规模配置](configs/small.json)，编码器训练 200 步，推荐模型训练 6 轮，束宽为 30。按验证集负对数似然选择的检查点均为第 6 轮。

完成快速示例后，可继续运行三组对照。

```bash
for m in 0 1; do
  siger train --tokenizer runs/srq.pt --magnitudes "$m" --events runs/demo/events.jsonl --out "runs/srq-$m.pt"
  siger evaluate --model "runs/srq-$m.pt" --events runs/demo/events.jsonl
done
siger tokenize --rq --items runs/demo/items.jsonl --out runs/rq.pt
siger train --tokenizer runs/rq.pt --events runs/demo/events.jsonl --out runs/baseline.pt
siger evaluate --model runs/baseline.pt --events runs/demo/events.jsonl
```

## 接入数据

每个商品需要一个等长向量，每条交互包含用户、商品和时间戳。只使用拟合时已经可用的商品与特征构建商品库。每个用户最后一次交互用于测试，倒数第二次用于验证。相同用户在同一时间的多个不同事件无法确定先后，原始输入应先消除歧义。

[数据说明](docs/data.md)给出 JSONL 示例。也可以按[数据来源](https://amazon-reviews-2023.github.io/)的使用条款取得对应的本地文件，然后运行以下命令。

```bash
siger amazon --reviews All_Beauty.jsonl.gz --metadata meta_All_Beauty.jsonl.gz --out runs/reviews --limit 50000
siger tokenize --items runs/reviews/items.jsonl --config configs/three-level.json --out runs/review-tok.pt
siger train --tokenizer runs/review-tok.pt --events runs/reviews/events.jsonl --out runs/review-model.pt
siger evaluate --model runs/review-model.pt --events runs/reviews/events.jsonl
```

转换器用商品标题词频构造向量，只读取指定数量的评论并扫描对应元数据。评论时间反映发出评论的时刻。这个近似任务与真实曝光后的点击预测有差异。

## 代码阅读顺序

1. [投影、残差更新和分桶](src/siger/quantization.py)对应公式 1、4 至 7。
2. [编码和解码](src/siger/model.py)对应公式 8。[前缀树检索](src/siger/search.py)先对当前位置的完整词表计算对数概率，再排除无效路径。
3. [训练与评估](src/siger/engine.py)保存验证损失最低的模型和商品索引。
4. [检索测试](tests/test_retrieval.py)验证束宽足够时，搜索结果与逐个商品计算的完整序列得分一致。[方法说明](docs/method.md)列出梯度路径和工程配置。

```bash
python -m pip install -e '.[dev]'
ruff check src examples tests
python -m pytest -q
python -m build
```

本项目覆盖两阶段推荐流程。公开数据转换器使用人工样例验证。尚未运行完整 Amazon 数据实验、联合优化、语言模型后训练或多 GPU 实验。上表只报告本次人工数据结果。

[MIT 许可证](LICENSE) · [论文引用](CITATION.cff)
