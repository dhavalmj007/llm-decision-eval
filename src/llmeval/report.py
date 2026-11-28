"""Markdown report for one evaluation run."""

from __future__ import annotations

from .dataset import Example
from .metrics import (binary_scores, bootstrap_ci, confusion, disagreements_by_category,
                      run_to_run_spread)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_report(examples: list[Example], runs: list[list[str]], positive: str, *,
                 title: str = "Evaluation report", max_examples: int = 5) -> str:
    human = [e.label for e in examples]
    first = runs[0]
    s = binary_scores(human, first, positive)
    lo, hi = bootstrap_ci(human, first, positive, "f1")
    lines = [f"# {title}", "",
             f"{s.n} held-out examples, positive label `{positive}`.", "",
             "## Headline", "",
             "| Metric | Value |", "| --- | --- |",
             f"| Precision on `{positive}` | {_pct(s.precision)} |",
             f"| Recall on `{positive}` | {_pct(s.recall)} |",
             f"| F1 | {_pct(s.f1)} (95% CI {_pct(lo)}–{_pct(hi)}) |",
             f"| Accuracy | {_pct(s.accuracy)} |"]
    unparsed = sum(d == "unparsed" for d in first)
    if unparsed:
        lines.append(f"| Unparsed outputs | {unparsed} |")
    if len(runs) > 1:
        a, b = run_to_run_spread(runs, human, positive, "f1")
        lines += ["", f"Across {len(runs)} repeated runs F1 ranged {_pct(a)}–{_pct(b)}. "
                  "Treat a prompt change smaller than this spread as noise."]

    lines += ["", "## Confusion matrix (rows = human, columns = model)", ""]
    conf = confusion(human, first)
    labs = sorted({*human, *first})
    lines.append("| human \\ model | " + " | ".join(labs) + " |")
    lines.append("| --- |" + " --- |" * len(labs))
    for h in labs:
        lines.append(f"| {h} | " + " | ".join(str(conf.get((h, m), 0)) for m in labs) + " |")

    lines += ["", "## Where it disagrees, by human reason", "",
              "| Reason category | Examples | Wrong | Error rate |", "| --- | --- | --- | --- |"]
    for cat, n, wrong, rate in disagreements_by_category(human, first, [e.category for e in examples]):
        lines.append(f"| {cat} | {n} | {wrong} | {_pct(rate)} |")

    misses = [(e, d) for e, d in zip(examples, first) if e.label != d][:max_examples]
    if misses:
        lines += ["", "## Sample disagreements", ""]
        for e, d in misses:
            snippet = e.text.replace("\n", " ")
            snippet = snippet[:160] + ("…" if len(snippet) > 160 else "")
            lines.append(f"- **{e.id}** human `{e.label}` ({e.category or 'no reason'}), "
                         f"model `{d}`: {snippet}")
    return "\n".join(lines) + "\n"
