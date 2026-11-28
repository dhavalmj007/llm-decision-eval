"""LLM-as-judge for criteria code can't check, and its calibration against human labels."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .providers import Provider

JUDGE_TEMPLATE = """You are reviewing one piece of text against one criterion.

Criterion: {criterion}

Context:
{context}

Text to review:
{text}

Write a short critique (2-4 sentences) explaining your reasoning, then end with a
final line that is exactly `VERDICT: PASS` or `VERDICT: FAIL`."""


@dataclass
class Verdict:
    passed: bool | None   # None = judge output could not be parsed
    critique: str


class LLMJudge:
    """Binary pass/fail judge for ONE criterion. Keep one judge per criterion."""

    def __init__(self, provider: Provider, criterion: str, *, model: str = "",
                 examples: str = "", template: str = JUDGE_TEMPLATE):
        self.provider, self.criterion, self.model = provider, criterion, model
        self.template = template
        # Few-shot critiques written by the domain expert go here, verbatim.
        self.examples = examples

    def __call__(self, text: str, context: str = "") -> Verdict:
        crit = self.criterion + (f"\n\nExamples of expert judgements:\n{self.examples}" if self.examples else "")
        prompt = self.template.format(criterion=crit, context=context or "(none)", text=text)
        out = self.provider.complete(prompt, model=self.model, temperature=0.0)
        m = re.search(r"VERDICT:\s*(PASS|FAIL)", out, re.IGNORECASE)
        return Verdict(None if not m else m.group(1).upper() == "PASS", out.strip())


@dataclass
class Calibration:
    n: int
    tpr: float        # of drafts the human passed, share the judge passed
    tnr: float        # of drafts the human failed, share the judge failed
    agreement: float
    unparsed: int

    def trustworthy(self, min_rate: float = 0.8) -> bool:
        return self.n >= 20 and self.tpr >= min_rate and self.tnr >= min_rate and self.unparsed == 0


def calibrate(human: list[bool], judge: list[bool | None]) -> Calibration:
    """Compare judge verdicts with human labels on the SAME drafts.

    Use drafts the judge's few-shot examples were NOT taken from, or the agreement
    is inflated. Report TPR and TNR separately: a judge that passes everything has
    perfect TPR and useless TNR.
    """
    if len(human) != len(judge):
        raise ValueError("lists must be the same length")
    pos = [j for h, j in zip(human, judge) if h]
    neg = [j for h, j in zip(human, judge) if not h]
    tpr = sum(j is True for j in pos) / len(pos) if pos else 0.0
    tnr = sum(j is False for j in neg) / len(neg) if neg else 0.0
    agree = sum((j is not None and j == h) for h, j in zip(human, judge)) / len(human) if human else 0.0
    return Calibration(len(human), tpr, tnr, agree, sum(j is None for j in judge))
