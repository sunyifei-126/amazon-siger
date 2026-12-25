"""Render a standalone catalog report. Only collapsed examples include product IDs."""

from collections import defaultdict
from html import escape
from pathlib import Path

import torch

from .engine import checkpoint

STYLE = """
*{box-sizing:border-box}
body{background:#f4f6f5;color:#142a35;font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:990px;margin:auto;padding:2.2rem 1.2rem 4rem}
header{border-bottom:2px solid #10313b;padding-bottom:1.5rem}
h1{font-size:clamp(2rem,5vw,3rem);letter-spacing:-.045em;margin:.35rem 0}
h2{letter-spacing:-.025em;margin:1.8rem 0 .35rem}
p{color:#465d67;margin:.4rem 0 1.1rem}
small{letter-spacing:.1em;font-weight:700;color:#096c62}
code,b,td{font-variant-numeric:tabular-nums}
code{color:#104f51;overflow-wrap:anywhere}
section,details{background:white;border:1px solid #d7e1e0;padding:1.15rem;border-radius:14px;margin:.9rem 0}
summary{color:#095b54;cursor:pointer;font-weight:650}
section{display:none}
label{display:inline-block;padding:.5rem .85rem;border:1px solid #a9beba;border-radius:24px;margin:.2rem;cursor:pointer}
input{position:absolute;opacity:0;pointer-events:none}
input:focus-visible+label{outline:3px solid #ed952d}
input:checked+label{background:#0e625b;border-color:#0e625b;color:white}
table{border-collapse:collapse;width:100%;font-size:.91rem}
th,td{text-align:left;padding:.5rem;border-bottom:1px solid #e6ebea}
th{font-weight:600;color:#4e646d}
.scroll{overflow:auto}
.track{height:12px;background:#f3b678;overflow:hidden;border-radius:12px;margin:.6rem 0}
.track i{display:block;background:#0d8879;height:100%}
.bins{height:100px;display:flex;gap:3px;align-items:flex-end;margin:.5rem 0}
.bins i{flex:1;background:#579da2;min-width:1px;border-radius:3px 3px 0 0}
.bins i:hover{background:#0e625b}
"""


def grouped(names, codes, scales, bins, count):
    groups = defaultdict(list)
    for name, c, s, b in zip(names, codes, scales, bins, strict=True):
        groups[tuple(c + b[:count])].append((name, s, b))
    n = len(names)
    percent = 100 * len(groups) / n
    mode = "checked" if count == 0 else ""
    label = f'<input type="radio" name="count" id="m{count}" {mode}><label for="m{count}">+{count} bins</label>'
    html = [
        f'<section id="view{count}"><b>{len(groups)} distinct IDs / {n} items</b>',
        f'<div class="track"><i style="width:{percent:.4f}%"></i></div>',
        f"<p>Collision rate {100 - percent:.2f}% · {n - len(groups)} extra items sharing an ID</p>",
    ]
    shared = sorted(
        ((k, v) for k, v in groups.items() if len(v) > 1), key=lambda pair: -len(pair[1])
    )
    if shared:
        html.append(
            "<p>Up to eight largest shared IDs, each with up to eight items. "
            "Compare the unused bin positions to see which items can still separate.</p>"
        )
    else:
        html.append("<p>Every item is distinct before the ordinal suffix.</p>")
    for prefix, rows in shared[:8]:
        html.append(
            f"<details><summary>{len(rows)} products · {list(prefix)}</summary>"
            '<div class="scroll"><table><tr><th>Item</th><th>Signed coefficients</th>'
            "<th>All bins</th><th>Ordinal</th></tr>"
        )
        for ordinal, (name, scales_row, bins_row) in enumerate(rows[:8]):
            values = " / ".join(f"{v:.4f}" for v in scales_row)
            html.append(
                f"<tr><td><code>{escape(name)}</code></td><td>{values}</td>"
                f"<td>{bins_row}</td><td>{ordinal}</td></tr>"
            )
        html.append("</table></div></details>")
    html.append("</section>")
    return label, "".join(html)


def render(tokenizer: Path) -> str:
    state = checkpoint(tokenizer, "tokenizer")
    cfg = state["config"]
    names = state["names"]
    codes, scales, bins = (state[k].tolist() for k in ("codes", "scales", "bins"))
    counts = range(cfg["levels"] + 1 if state["scaled"] else 1)
    rules = "".join(f"#m{m}:checked ~ #view{m}{{display:block}}" for m in counts)
    mode = "SRQ" if state["scaled"] else "RQ"
    parts = [
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>SIGER catalog explorer</title><style>{STYLE}{rules}</style><body><main>",
        f"<header><small>SIGER &nbsp; / &nbsp; {mode} · {len(names)} ITEMS</small>",
        "<h1>Which items share an identifier?</h1>",
        f"{cfg['levels']} levels · {cfg['codewords']} directions per level</header>",
        "<h2>Identifier collisions</h2><p>Choose how many magnitude tokens to append. "
        "Teal shows distinct IDs, orange shows remaining collisions. All counts exclude the suffix.</p>",
    ]
    views = [grouped(names, codes, scales, bins, m) for m in counts]
    parts.extend(label for label, _ in views)
    parts.extend(view for _, view in views)
    if state["scaled"]:
        parts.append(
            "<h2>Projection coefficients</h2><p>Bars show items per bin, "
            "scaled to the largest count within each level. Open a level for exact values.</p>"
        )
        for level, column in enumerate(state["bins"].T):
            hist = torch.bincount(column, minlength=cfg["bins"]).tolist()
            edges = [-float("inf"), *state["cuts"][level].tolist(), float("inf")]
            means = state["means"][level].tolist()
            usage = state["report"]["usage"][level]
            parts.append(
                f"<details><summary>Level {level + 1} · {usage} directions used</summary>"
                '<div class="bins">'
            )
            for j, n in enumerate(hist):
                parts.append(
                    f'<i title="Bin {j} · {n} items" style="height:{100 * n / max(hist):.3f}%"></i>'
                )
            parts.append(
                '</div><div class="scroll"><table><tr><th>Bin</th>'
                "<th>Interval</th><th>Items</th><th>Mean</th></tr>"
            )
            for j, n in enumerate(hist):
                mean = f"{means[j]:.5f}" if n else "—"
                parts.append(
                    f"<tr><td>{j}</td><td>[{edges[j]:.5f}, {edges[j + 1]:.5f})</td>"
                    f"<td>{n}</td><td>{mean}</td></tr>"
                )
            parts.append("</table></div></details>")
    parts.append("</main></body></html>")
    return "".join(parts)
