"""Two-stage generative retrieval on CPU."""

import argparse
import json
from pathlib import Path

import torch

from .config import Config
from .data import amazon, generate, write_jsonl
from .engine import Retriever, tokenize, train
from .explore import render


def main(argv=None):
    parser = argparse.ArgumentParser(description="SIGER next-item recommendation")
    sub = parser.add_subparsers(dest="command", required=True)
    toy = sub.add_parser(
        "generate", help="Generate a toy catalog and chronological interactions"
    )
    toy.add_argument("--users", type=int, default=96)
    toy.add_argument("--seed", type=int, default=25)
    public = sub.add_parser("amazon", help="Read local Amazon Reviews 2023 JSONL or JSONL.GZ")
    public.add_argument("--reviews", type=Path, required=True)
    public.add_argument("--metadata", type=Path, required=True)
    public.add_argument("--limit", type=int, default=50000)
    public.add_argument("--width", type=int, default=128)
    tok = sub.add_parser("tokenize", help="Fit the tokenizer, bins and catalog assignments")
    tok.add_argument("--items", type=Path, required=True)
    tok.add_argument("--config", type=Path)
    tok.add_argument("--steps", type=int, default=200)
    tok.add_argument("--rq", action="store_true", help="Use fixed-unit residual quantization")
    rec = sub.add_parser("train", help="Train on prefixes and select the lowest validation NLL")
    rec.add_argument("--tokenizer", type=Path, required=True)
    rec.add_argument("--epochs", type=int, default=6)
    rec.add_argument(
        "--magnitudes", type=int, help="Number of leading magnitude bins to retain"
    )
    report = sub.add_parser("explore", help="Inspect SID collisions in a local HTML report")
    report.add_argument("--tokenizer", type=Path, required=True)
    for cmd in (toy, public, tok, rec, report):
        cmd.add_argument("--out", type=Path, required=True)
    test = sub.add_parser("evaluate", help="Recall and NDCG at 3, 5 and 10")
    score = sub.add_parser("predict", help="Retrieve catalog items for JSONL histories")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--top-k", type=int, default=5)
    score.add_argument("--out", type=Path)
    for cmd in (rec, test):
        cmd.add_argument("--events", type=Path, required=True)
    for cmd in (test, score):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--beam", type=int, default=30)
    args = parser.parse_args(argv)
    if getattr(args, "out", None) is not None:
        inputs = {
            v.resolve() for k, v in vars(args).items() if k != "out" and isinstance(v, Path)
        }
        outputs = (
            [args.out / n for n in ("events.jsonl", "items.jsonl")]
            if args.command in ("generate", "amazon")
            else [args.out]
        )
        if any(f.resolve() in inputs for f in outputs):
            parser.error("choose an output path distinct from the inputs")
    torch.set_num_threads(1)
    if args.command == "generate":
        result = generate(args.out, args.users, args.seed)
    elif args.command == "amazon":
        result = amazon(args.reviews, args.metadata, args.out, args.limit, args.width)
    elif args.command == "tokenize":
        cfg = (
            Config(**json.loads(args.config.read_text(encoding="utf-8")))
            if args.config
            else Config()
        )
        result = tokenize(args.items, args.out, cfg, args.steps, not args.rq)
    elif args.command == "train":
        result = train(args.tokenizer, args.events, args.out, args.epochs, args.magnitudes)
    elif args.command == "explore":
        page = render(args.tokenizer)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(page, encoding="utf-8")
        return
    elif args.command == "evaluate":
        result = Retriever(args.model).evaluate(args.events, args.beam)
    else:
        predictions = Retriever(args.model).predict(args.input, args.beam, args.top_k)
        if args.out:
            write_jsonl(args.out, predictions)
        else:
            for row in predictions:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False))
        return
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
