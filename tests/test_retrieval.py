import math

import pytest
import torch

from siger import Config, Generator
from siger.data import pack
from siger.engine import ranking_metrics
from siger.search import CatalogIndex


@pytest.fixture
def setup():
    ids = torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 0], [2, 1, 0], [2, 0, 0]])
    model = Generator(Config(dropout=0.0), [3, 2, 2]).eval()
    return ids, model


def test_causal_teacher_forcing(setup):
    ids, model = setup
    history = pack([[0, 1], [0, 1]], ids)
    out = model(history, ids[[0, 3]])
    assert [x.size(1) for x in out] == [3, 2, 2]
    torch.testing.assert_close(out[0][0], out[0][1])
    other = model(history, ids[[3, 4]])
    for j in (0, 1):
        torch.testing.assert_close(other[j][0], other[j][1])
    model.loss(history, ids[[0, 3]]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.embedding.weight.grad[0].eq(0).all()


@pytest.mark.parametrize("sequence", [[], [0], [0, 3]])
def test_cold_start_and_padding_invariance(setup, sequence):
    ids, model = setup
    solo = model(pack([sequence], ids), ids[:1])
    mixed = model(pack([sequence, [1, 2, 3, 4]], ids), ids[:2])
    for a, b in zip(solo, mixed, strict=True):
        torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
        assert torch.isfinite(a).all()


def test_exhaustive_beam_equals_teacher_forced_scores(setup):
    ids, model = setup
    index = CatalogIndex(ids)
    histories = [[], [1, 3]]
    ranks = index.search(model, pack(histories, ids), beam=len(ids), k=len(ids))
    for history, ranking in zip(histories, ranks, strict=True):
        scores = model(pack([history] * len(ids), ids), ids)
        joint = sum(
            s.log_softmax(-1).gather(1, ids[:, j, None]).squeeze(1)
            for j, s in enumerate(scores)
        )
        expected = sorted(enumerate(joint.tolist()), key=lambda p: -p[1])
        assert [i for i, _ in ranking] == [i for i, _ in expected]
        for i, s in ranking:
            assert s == pytest.approx(float(joint[i].detach()), abs=1e-5)


def test_invalid_prefixes_and_suffixes_never_returned(setup):
    ids, model = setup
    with pytest.raises(ValueError):
        CatalogIndex(ids[:, :2])
    idx = CatalogIndex(ids)
    with pytest.raises(ValueError, match="beam"):
        idx.search(model, pack([[0]], ids), 1, 3)
    with torch.no_grad():
        for layer in model.outputs:
            layer.weight.zero_()
            layer.bias.zero_()
        model.outputs[0].bias[1] = 20.0
        model.outputs[1].bias[1] = 20.0
        model.outputs[2].bias[1] = 20.0
    # The unconstrained prediction (1,1,1) is absent, (1,0,0) is the only valid path.
    assert idx.search(model, pack([[2]], ids), 1, 1)[0][0][0] == 2


def test_single_truth_ranking_metrics():
    r = ranking_metrics([1, 3, 4, 10, None])
    assert r["recall@3"] == 0.4 and r["recall@5"] == 0.6 and r["recall@10"] == 0.8
    assert r["ndcg@5"] == pytest.approx((1 + 0.5 + 1 / math.log2(5)) / 5)
