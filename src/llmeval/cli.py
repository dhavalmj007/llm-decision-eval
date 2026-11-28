"""Command line: `llmeval split` and `llmeval run`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import dataset
from .report import build_report
from .runner import run_prompt


def _split(a: argparse.Namespace) -> int:
    exs = dataset.load(a.data)
    dev, hold = dataset.stratified_split(exs, a.holdout, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset.save_jsonl(dev, out / "dev.jsonl")
    dataset.save_jsonl(hold, out / "holdout.jsonl")
    print(f"{len(dev)} dev / {len(hold)} held-out examples written to {out}")
    return 0


def _run(a: argparse.Namespace) -> int:
    from .providers import AnthropicProvider  # only needed for real runs

    exs = dataset.load(a.data)
    template = Path(a.prompt).read_text(encoding="utf-8")
    system = Path(a.system).read_text(encoding="utf-8") if a.system else ""
    labels = [x.strip() for x in a.labels.split(",")]
    res = run_prompt(exs, template, AnthropicProvider(), labels, system=system, model=a.model,
                     temperature=a.temperature, repeats=a.repeats, cache_dir=a.cache)
    report = build_report(exs, res.decisions, a.positive, title=a.title)
    if a.out:
        Path(a.out).write_text(report, encoding="utf-8")
        print(f"report written to {a.out} ({res.calls} API calls, {res.cache_hits} cache hits)")
    else:
        print(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llmeval", description="Evaluate LLM decisions against human labels.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="stratified dev / held-out split")
    s.add_argument("data")
    s.add_argument("--out", default="splits")
    s.add_argument("--holdout", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(func=_split)

    r = sub.add_parser("run", help="run a prompt via the Anthropic API and write a report")
    r.add_argument("data", help="held-out .jsonl or .csv")
    r.add_argument("--prompt", required=True, help="template file containing {text}")
    r.add_argument("--system", help="optional system prompt file")
    r.add_argument("--labels", required=True, help="comma-separated, e.g. bid,skip")
    r.add_argument("--positive", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--cache", default=".llmeval_cache")
    r.add_argument("--title", default="Evaluation report")
    r.add_argument("--out")
    r.set_defaults(func=_run)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
