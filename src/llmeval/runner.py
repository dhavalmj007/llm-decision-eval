"""Run a prompt over examples, with an on-disk cache so re-runs cost nothing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .dataset import Example
from .providers import Provider


def parse_label(output: str, labels: list[str]) -> str:
    """Find the decision in model output.

    Prefers an explicit `DECISION: <label>` line; otherwise the first allowed label
    that appears as a whole word. Returns "unparsed" when none is found, so parse
    failures are counted as errors instead of silently guessed.
    """
    m = re.search(r"decision\s*[:=]\s*([a-z_\-]+)", output, re.IGNORECASE)
    if m and m.group(1).lower() in labels:
        return m.group(1).lower()
    positions = []
    for lab in labels:
        hit = re.search(r"\b" + re.escape(lab) + r"\b", output, re.IGNORECASE)
        if hit:
            positions.append((hit.start(), lab))
    return min(positions)[1] if positions else "unparsed"


class Cache:
    def __init__(self, directory: str | Path | None):
        self.dir = Path(directory) if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        if not self.dir:
            return None
        p = self.dir / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8"))["output"] if p.exists() else None

    def put(self, key: str, output: str) -> None:
        if self.dir:
            (self.dir / f"{key}.json").write_text(json.dumps({"output": output}), encoding="utf-8")


@dataclass
class RunResult:
    decisions: list[list[str]]   # one list per repeat, aligned with examples
    outputs: list[list[str]]
    cache_hits: int
    calls: int


def run_prompt(
    examples: list[Example], template: str, provider: Provider, labels: list[str], *,
    system: str = "", model: str = "", temperature: float = 0.0, repeats: int = 1,
    cache_dir: str | Path | None = ".llmeval_cache",
) -> RunResult:
    """Fill `{text}` in the template for each example and collect parsed decisions.

    `repeats` > 1 re-asks the same question to measure run-to-run noise; each repeat
    has its own cache entry so the noise estimate is real, not a cached copy.
    """
    if "{text}" not in template:
        raise ValueError("template must contain {text}")
    labels = [lab.lower() for lab in labels]
    cache = Cache(cache_dir)
    decisions, outputs = [], []
    hits = calls = 0
    for r in range(repeats):
        run_d, run_o = [], []
        for ex in examples:
            prompt = template.replace("{text}", ex.text)
            k = cache.key(provider.name, model, system, prompt, str(temperature), str(r))
            out = cache.get(k)
            if out is None:
                out = provider.complete(prompt, system=system, model=model, temperature=temperature)
                cache.put(k, out)
                calls += 1
            else:
                hits += 1
            run_o.append(out)
            run_d.append(parse_label(out, labels))
        decisions.append(run_d)
        outputs.append(run_o)
    return RunResult(decisions, outputs, hits, calls)
