"""Scoring model decisions against human labels."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class BinaryScores:
    positive: str
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else 0.0


def binary_scores(human: list[str], model: list[str], positive: str) -> BinaryScores:
    if len(human) != len(model):
        raise ValueError("human and model lists must be the same length")
    tp = fp = fn = tn = 0
    for h, m in zip(human, model):
        hp, mp = h == positive, m == positive
        if hp and mp:
            tp += 1
        elif mp:
            fp += 1
        elif hp:
            fn += 1
        else:
            tn += 1
    return BinaryScores(positive, tp, fp, fn, tn)


def confusion(human: list[str], model: list[str]) -> dict[tuple[str, str], int]:
    """Counts keyed by (human, model)."""
    return dict(Counter(zip(human, model)))


def disagreements_by_category(
    human: list[str], model: list[str], categories: list[str]
) -> list[tuple[str, int, int, float]]:
    """Per human reason category: (category, n, wrong, error_rate), worst first."""
    totals: dict[str, int] = defaultdict(int)
    wrong: dict[str, int] = defaultdict(int)
    for h, m, c in zip(human, model, categories):
        c = c or "(uncategorised)"
        totals[c] += 1
        wrong[c] += h != m
    rows = [(c, totals[c], wrong[c], wrong[c] / totals[c]) for c in totals]
    return sorted(rows, key=lambda r: (-r[2], -r[3], r[0]))


def bootstrap_ci(
    human: list[str], model: list[str], positive: str, metric: str = "f1",
    n_boot: int = 1000, alpha: float = 0.05, seed: int = 7,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for precision, recall, f1 or accuracy."""
    if not human:
        return (0.0, 0.0)
    rng = random.Random(seed)
    idx = range(len(human))
    vals = []
    for _ in range(n_boot):
        s = [rng.choice(idx) for _ in idx]
        bs = binary_scores([human[i] for i in s], [model[i] for i in s], positive)
        vals.append(getattr(bs, metric))
    vals.sort()
    lo = vals[int(alpha / 2 * n_boot)]
    hi = vals[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def run_to_run_spread(runs: list[list[str]], human: list[str], positive: str,
                      metric: str = "f1") -> tuple[float, float]:
    """(min, max) of a metric across repeated runs of the same prompt: the noise floor."""
    vals = [getattr(binary_scores(human, r, positive), metric) for r in runs]
    return (min(vals), max(vals)) if vals else (0.0, 0.0)
