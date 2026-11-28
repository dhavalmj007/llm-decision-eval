"""Labelled examples: loading, validation and a stratified held-out split."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("id", "text", "label")


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str
    category: str = ""
    reason: str = ""
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def _row_to_example(row: dict, line: int) -> Example:
    missing = [k for k in REQUIRED if not str(row.get(k, "")).strip()]
    if missing:
        raise ValueError(f"row {line}: missing required field(s) {missing}")
    known = {"id", "text", "label", "category", "reason"}
    return Example(
        id=str(row["id"]).strip(),
        text=str(row["text"]),
        label=str(row["label"]).strip().lower(),
        category=str(row.get("category", "") or "").strip(),
        reason=str(row.get("reason", "") or "").strip(),
        meta={k: v for k, v in row.items() if k not in known},
    )


def load(path: str | Path) -> list[Example]:
    """Load examples from .csv or .jsonl. Ids must be unique."""
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    elif path.suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        raise ValueError(f"unsupported file type: {path.suffix} (use .csv or .jsonl)")
    examples = [_row_to_example(r, i + 2) for i, r in enumerate(rows)]
    seen: set[str] = set()
    for ex in examples:
        if ex.id in seen:
            raise ValueError(f"duplicate id: {ex.id}")
        seen.add(ex.id)
    return examples


def save_jsonl(examples: list[Example], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for ex in examples:
            row = {"id": ex.id, "text": ex.text, "label": ex.label,
                   "category": ex.category, "reason": ex.reason, **ex.meta}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stratified_split(
    examples: list[Example], holdout_frac: float = 0.2, seed: int = 13
) -> tuple[list[Example], list[Example]]:
    """Split into (dev, holdout), keeping the label x category mix similar in both.

    Each (label, category) group contributes round(n * holdout_frac) examples to the
    held-out set, so small groups are still represented when they have 3+ members.
    The split is deterministic for a given seed.
    """
    if not 0 < holdout_frac < 1:
        raise ValueError("holdout_frac must be between 0 and 1")
    groups: dict[tuple[str, str], list[Example]] = defaultdict(list)
    for ex in examples:
        groups[(ex.label, ex.category)].append(ex)
    rng = random.Random(seed)
    dev, holdout = [], []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda e: e.id)
        rng.shuffle(items)
        k = round(len(items) * holdout_frac)
        if len(items) >= 3:
            k = max(k, 1)
        holdout.extend(items[:k])
        dev.extend(items[k:])
    return sorted(dev, key=lambda e: e.id), sorted(holdout, key=lambda e: e.id)
