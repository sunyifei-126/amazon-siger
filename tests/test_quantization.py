import pytest
import torch

from siger import Config, Tokenizer
from siger.quantization import bucketize, collision_rate, fit_bins, identifiers, select


def test_projection_coefficients_are_signed_and_nonunit():
    v = torch.tensor([[-6.0, 1.0], [1.0, 9.0], [0.0, 0.0]])
    book = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    index, scale, part = select(v, book)
    assert index.tolist()[:2] == [1, 2]
    torch.testing.assert_close(scale, torch.tensor([-3.0, 3.0, 0.0]))
    torch.testing.assert_close(part, torch.tensor([[-6.0, 0.0], [0.0, 9.0], [0.0, 0.0]]))
    torch.testing.assert_close(select(v, torch.zeros_like(book))[2], torch.zeros_like(v))


def test_projection_matches_bruteforce_and_beats_unit_update():
    x = torch.randn(11, 7, dtype=torch.float64)
    book = torch.randn(5, 7, dtype=torch.float64)
    idx, _, part = select(x, book)
    coeff = (x[:, None, :] * book).sum(-1) / book.square().sum(-1)
    errors = (x[:, None, :] - coeff[:, :, None] * book).square().sum(-1)
    assert torch.equal(idx, errors.argmin(1))
    fixed, ones, unit_part = select(x, book, scaled=False)
    assert torch.equal(fixed, torch.cdist(x, book).argmin(1))
    assert ones.eq(1).all()
    assert ((x - part).norm(dim=-1) <= (x - unit_part).norm(dim=-1) + 1e-9).all()
    _, _, rescaled = select(x, book * torch.tensor([-2.0, 0.5, 1.0, 1.5, 3.0])[:, None])
    torch.testing.assert_close(part, rescaled)


def test_each_step_orthogonal_to_current_codeword():
    model = Tokenizer(8, Config(levels=3))
    x = torch.randn(7, model.cfg.latent)
    out = model.decompose(x)
    chosen = model.books[torch.arange(3), out.codes]
    dot = (chosen * out.residuals).sum(-1)
    torch.testing.assert_close(dot, torch.zeros_like(dot), atol=1e-6, rtol=0)
    torch.testing.assert_close(model.compose(out.codes, out.scales), out.latent)
    torch.testing.assert_close(x - out.latent, out.residuals[:, -1])


@pytest.mark.parametrize("scaled", [True, False])
def test_tokenizer_finite_gradients(scaled):
    model = Tokenizer(10, Config(), scaled)
    model(torch.randn(20, 10)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.books.grad.abs().sum() > 0
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.decoder[0].weight.grad.abs().sum() > 0


def test_codebook_update_cannot_train_encoder_without_commitment():
    model = Tokenizer(8, Config(beta=0.0))
    r = torch.randn(4, 12, requires_grad=True)
    model.decompose(r).loss.backward()
    assert r.grad.eq(0).all()
    assert model.books.grad.abs().sum() > 0


def test_per_level_quantiles_equality_and_empty_bins():
    coeff = torch.tensor([[-3.0, 8.0], [-1.0, 8.0], [1.0, 8.0], [3.0, 8.0]])
    cuts, means, bins = fit_bins(coeff, 2)
    torch.testing.assert_close(cuts, torch.tensor([[0.0], [8.0]]))
    torch.testing.assert_close(means, torch.tensor([[-2.0, 2.0], [8.0, 8.0]]))
    assert bins.tolist() == [[0, 1], [0, 1], [1, 1], [1, 1]]
    assert bucketize(torch.tensor([[0.0, 8.0]]), cuts).tolist() == [[1, 1]]
    cuts, means, _ = fit_bins(coeff, 8)
    assert torch.isfinite(means).all()
    assert bucketize(torch.tensor([[9.0, 8.0]]), cuts).tolist() == [[7, 7]]


def test_code_tokens_first_and_suffix_last():
    codes = torch.tensor([[0, 1], [0, 1], [0, 1], [1, 1]])
    bins = torch.tensor([[3, 2], [3, 2], [3, 1], [3, 1]])
    ids, size = identifiers(codes, bins, 2)
    assert size == 2
    assert ids.tolist() == [[0, 1, 3, 2, 0], [0, 1, 3, 2, 1], [0, 1, 3, 1, 0], [1, 1, 3, 1, 0]]
    assert collision_rate(codes) == 0.5
    assert collision_rate(ids[:, :-1]) == 0.25
    assert collision_rate(ids) == 0
    assert identifiers(codes, bins, 0)[1] == 3
    with pytest.raises(ValueError):
        identifiers(codes, bins, 3)
