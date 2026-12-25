import gzip
import json

import pytest
import torch

from siger import Config, Tokenizer
from siger.cli import main
from siger.data import amazon, read_catalog, read_jsonl, requests, split_events, write_jsonl
from siger.engine import Retriever, checkpoint


def test_sorted_time_splits_and_truncation(tmp_path):
    path = tmp_path / "events.jsonl"
    names = list("abcdef")
    events = [dict(user="s", time=i, item=n) for i, n in enumerate(names)]
    write_jsonl(path, reversed(events))
    parts = split_events(path, names, 2)
    assert parts["train"] == [([0], 1), ([0, 1], 2), ([1, 2], 3)]
    assert parts["valid"] == [([2, 3], 4)]
    assert parts["test"] == [([3, 4], 5)]
    events[-1]["time"] = 4
    write_jsonl(path, events)
    with pytest.raises(ValueError, match="ambiguous"):
        split_events(path, names, 2)


@pytest.mark.parametrize("features", [[1.0, 2.0], [], [True], ["1"]])
def test_invalid_catalog(tmp_path, features):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, [{"item": "x", "features": [0.0]}, {"item": "y", "features": features}])
    with pytest.raises(ValueError):
        read_catalog(path)


def test_identity_and_requests(tmp_path):
    path = tmp_path / "sample.jsonl"
    write_jsonl(path, [dict(item="x", features=[0.0])] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        read_catalog(path)
    write_jsonl(path, [dict(request="q", history=["b", "x", "b"])])
    assert requests(path, ["x", "b"], 2) == {"q": [0, 1]}
    with pytest.raises(ValueError, match="outside"):
        requests(path, ["x"], 1)


def test_review_conversion_groups_ties_and_maps_users(tmp_path):
    meta = tmp_path / "meta.jsonl"
    log = tmp_path / "events.jsonl.gz"
    write_jsonl(meta, [dict(parent_asin=n, title="model " + n) for n in "abcde"])
    with gzip.open(log, "wt", encoding="utf-8") as f:
        for time, item in [
            (1, "a"),
            (1, "a"),
            (4, "d"),
            (3, "c"),
            (2, "b"),
            (5, "a"),
            (5, "e"),
            (7, "missing"),
        ]:
            print(
                json.dumps(
                    dict(parent_asin=item, timestamp=time, user_id="temporary-reviewer")
                ),
                file=f,
            )
    out = tmp_path / "processed"
    stats = amazon(log, meta, out, width=16)
    assert stats == dict(items=4, users=1, events=4, ambiguous_times=1)
    names, vectors = read_catalog(out / "items.jsonl")
    assert names == list("abcd") and vectors.shape == (4, 16)
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(4))
    data = out / "events.jsonl"
    assert "temporary-reviewer" not in data.read_text()
    assert split_events(data, names, 8)["test"] == [([0, 1, 2], 3)]


@pytest.mark.parametrize("rq", [False, True])
def test_cli_end_to_end(tmp_path, capsys, rq):
    def run(*args):
        main(list(map(str, args)))
        return capsys.readouterr().out

    tok = tmp_path / "tok.pt"
    gen = tmp_path / "gen.pt"
    events = tmp_path / "events.jsonl"
    run("generate", "--users", 6, "--out", tmp_path)
    extra = ["--rq"] if rq else []
    run("tokenize", "--items", tmp_path / "items.jsonl", "--steps", 4, "--out", tok, *extra)
    snap = checkpoint(tok, "tokenizer")
    tokenizer = Tokenizer(snap["dim"], Config(**snap["config"]), snap["scaled"])
    tokenizer.load_state_dict(snap["state"])
    names, x = read_catalog(tmp_path / "items.jsonl")
    assert names == snap["names"]
    out = tokenizer.decompose(tokenizer.encoder(x))
    torch.testing.assert_close(out.codes, snap["codes"])
    torch.testing.assert_close(out.scales, snap["scales"])
    history = json.loads(
        run("train", "--tokenizer", tok, "--events", events, "--epochs", 2, "--out", gen)
    )
    assert checkpoint(gen, "generator")["valid_nll"] == min(e["valid_nll"] for e in history)
    quality = json.loads(run("evaluate", "--model", gen, "--events", events))
    assert quality["queries"] == 6
    assert all(0 <= m <= 1 for m in quality["metrics"].values())
    source = tmp_path / "test.jsonl"
    write_jsonl(
        source,
        [dict(request="first", history=[]), dict(request="second", history=["p00", "p42"])],
    )
    results = tmp_path / "results.jsonl"
    run("predict", "--model", gen, "--input", source, "--out", results)
    rows = list(read_jsonl(results))
    engine = Retriever(gen)
    assert list(engine.predict(source)) == rows
    for row in rows:
        hits = row["results"]
        assert len({h["item"] for h in hits}) == 5
        for hit in hits:
            assert len(hit["tokens"]) == (3 if rq else 5)
            assert hit["tokens"] == engine.ids[names.index(hit["item"])].tolist()
    with pytest.raises(ValueError, match="generator"):
        Retriever(tok)
    if rq:
        with pytest.raises(ValueError, match="RQ"):
            run(
                "train", "--tokenizer", tok, "--events", events, "--out", gen, "--magnitudes", 1
            )
