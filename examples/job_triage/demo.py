"""End-to-end demo with stand-in "models", so it runs offline with no API key.

It compares two versions of a job-triage prompt on a held-out set, checks generated
drafts with code rules, and calibrates an LLM judge against human labels.
Swap the FunctionProviders for AnthropicProvider() to run the same flow on a real model.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from llmeval import (binary_scores, build_report, calibrate, from_config, load,  # noqa: E402
                     run_checks, run_prompt, stratified_split)
from llmeval.judge import LLMJudge  # noqa: E402
from llmeval.providers import FunctionProvider  # noqa: E402

TEMPLATE = "Decide whether to bid on this job. Reply with DECISION: bid or DECISION: skip.\n\n{text}"
FIT = ("MLOps", "LLM", "RAG", "computer vision", "Airflow", "SageMaker")


def prompt_v1(prompt: str) -> str:
    """Stand-in for the current prompt: bids on any skill match, ignores budget and client."""
    return "DECISION: bid" if any(k in prompt for k in FIT) else "DECISION: skip"


def prompt_v2(prompt: str) -> str:
    """Stand-in for a revised prompt: also skips budgets under $300 and unverified clients."""
    budget = int(re.search(r"\$(\d+)", prompt).group(1))
    if "not verified" in prompt or budget < 300:
        return "DECISION: skip"
    return prompt_v1(prompt)


def main() -> None:
    examples = load(HERE / "jobs.csv")
    dev, holdout = stratified_split(examples, holdout_frac=0.25)
    print(f"{len(dev)} dev / {len(holdout)} held-out\n")

    results = {}
    for name, fn in [("v1", prompt_v1), ("v2", prompt_v2)]:
        res = run_prompt(holdout, TEMPLATE, FunctionProvider(fn, name), ["bid", "skip"],
                         repeats=1, cache_dir=None)
        results[name] = res.decisions
        s = binary_scores([e.label for e in holdout], res.decisions[0], "bid")
        print(f"prompt {name}: precision {s.precision:.0%}, recall {s.recall:.0%}, F1 {s.f1:.0%}")

    report = build_report(holdout, results["v2"], "bid", title="Job triage: prompt v2 on held-out set")
    (HERE / "report_v2.md").write_text(report, encoding="utf-8")
    print("\nfull report: examples/job_triage/report_v2.md")

    # Draft checks: deterministic rules first.
    rules = from_config(json.loads((HERE / "rules.json").read_text()))
    drafts = [
        "Hi, I can build your RAG pipeline for $450 this week, with tests and a short handover.",
        "I am a hardworking rockstar ninja. Price $150.",
    ]
    print("\nDraft checks:")
    for d in drafts:
        fails = [f"{r.name} ({r.detail})" for r in run_checks(d, rules) if not r.passed]
        print(f"  {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)} <- {d[:50]}...")

    # Judge calibration: a stand-in judge compared with 24 human pass/fail labels.
    def fake_judge(prompt: str) -> str:
        text = prompt.split("Text to review:\n")[1].split("\n\nWrite a short critique")[0]
        ok = "your" in text.lower()
        return f"Addresses the client directly: {ok}.\nVERDICT: {'PASS' if ok else 'FAIL'}"

    judge = LLMJudge(FunctionProvider(fake_judge, "judge"), "Does the draft address the client's actual problem?")
    # 24 drafts: every third is generic. The human also failed draft 4, which the judge passes.
    texts = [f"Draft about your pipeline problem #{i}" if i % 3 else f"Generic draft #{i}" for i in range(24)]
    human = [i % 3 != 0 and i != 4 for i in range(24)]
    cal = calibrate(human, [judge(t).passed for t in texts])
    print(f"\nJudge calibration on {cal.n} drafts: TPR {cal.tpr:.0%}, TNR {cal.tnr:.0%}, "
          f"agreement {cal.agreement:.0%} -> {'usable' if cal.trustworthy() else 'not trustworthy yet'}")


if __name__ == "__main__":
    main()
