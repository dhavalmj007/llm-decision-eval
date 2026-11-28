"""Deterministic rule checks on generated text. Use these before reaching for an LLM judge."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


Check = Callable[[str], CheckResult]


def banned_phrases(phrases: list[str]) -> Check:
    pats = [(p, re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE)) for p in phrases]

    def check(text: str) -> CheckResult:
        hits = [p for p, rx in pats if rx.search(text)]
        return CheckResult("banned_phrases", not hits, ", ".join(hits))

    return check


def word_count(min_words: int = 0, max_words: int | None = None) -> Check:
    def check(text: str) -> CheckResult:
        n = len(text.split())
        ok = n >= min_words and (max_words is None or n <= max_words)
        return CheckResult("word_count", ok, f"{n} words")

    return check


_MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")


def price_floor(minimum: float) -> Check:
    """Every dollar amount quoted must be at or above the floor; at least one must be present."""

    def check(text: str) -> CheckResult:
        amounts = [float(m.replace(",", "")) for m in _MONEY.findall(text)]
        if not amounts:
            return CheckResult("price_floor", False, "no price quoted")
        low = [a for a in amounts if a < minimum]
        return CheckResult("price_floor", not low,
                           f"below floor: {low}" if low else f"min quoted ${min(amounts):g}")

    return check


def must_mention(terms: list[str], name: str = "must_mention") -> Check:
    def check(text: str) -> CheckResult:
        missing = [t for t in terms if t.lower() not in text.lower()]
        return CheckResult(name, not missing, f"missing: {missing}" if missing else "")

    return check


def from_config(cfg: dict) -> list[Check]:
    """Build checks from a dict, e.g. loaded from rules.json."""
    out: list[Check] = []
    if cfg.get("banned_phrases"):
        out.append(banned_phrases(cfg["banned_phrases"]))
    if "min_words" in cfg or "max_words" in cfg:
        out.append(word_count(cfg.get("min_words", 0), cfg.get("max_words")))
    if "price_floor" in cfg:
        out.append(price_floor(float(cfg["price_floor"])))
    if cfg.get("must_mention"):
        out.append(must_mention(cfg["must_mention"]))
    return out


def run_checks(text: str, checks: list[Check]) -> list[CheckResult]:
    return [c(text) for c in checks]
