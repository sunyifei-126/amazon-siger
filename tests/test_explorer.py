import torch

from siger.explore import render


def test_explorer_counts_and_escapes(tmp_path):
    path = tmp_path / "tok.pt"
    torch.save(
        dict(
            version=1,
            stage="tokenizer",
            scaled=True,
            config=dict(levels=1, codewords=2, bins=2),
            names=["a", "<unsafe>"],
            codes=torch.tensor([[0], [0]]),
            scales=torch.tensor([[-1.0], [1.0]]),
            bins=torch.tensor([[0], [1]]),
            means=torch.tensor([[-1.0, 1.0]]),
            cuts=torch.tensor([[0.0]]),
            report=dict(usage=[1]),
        ),
        path,
    )
    html = render(path)
    assert "<unsafe>" not in html and "&lt;unsafe&gt;" in html
    assert "Collision rate 50.00%" in html and "Collision rate 0.00%" in html
    assert html.count('<input type="radio"') == 2
    assert "https://" not in html and "<script" not in html
