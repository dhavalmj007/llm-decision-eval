# llm-decision-eval

**Did your prompt change make the model's decisions better, or just different?**

Teams change prompts "by feel". This small, dependency-free Python package turns the
decisions people have already made into an evaluation you can run before every change:

1. **A labelled eval set with a held-out split.** Load CSV or JSONL (`id`, `text`, `label`,
   optional `category` = the human's reason). The split is stratified by label *and* reason,
   so small categories still show up in the held-out set.
2. **A cached runner.** Fills your prompt template, calls the model, parses the decision
   (unparseable outputs are counted, never guessed) and caches every call, so re-runs are free.
   Repeat runs measure the run-to-run noise floor.
3. **Scores that point at the fix.** Precision and recall on the label you care about, a bootstrap
   confidence interval, a confusion matrix and **errors grouped by the human's reason**, so you
   see *which rule* the prompt misunderstands, not just a single number.
4. **Rule checks in code** for generated text: banned phrases, length, price floor, required terms.
5. **An LLM judge only where judgement is needed**, one criterion per judge, with
   `calibrate()` reporting true-positive and true-negative rates against human labels
   (a judge that passes everything has a perfect TPR and a useless TNR).

## Quick start

```bash
pip install -e ".[anthropic,dev]"

# 1. split your labelled examples
llmeval split my_decisions.csv --out splits

# 2. run a prompt (template must contain {text}) on the held-out set via the Anthropic API
export ANTHROPIC_API_KEY=...
llmeval run splits/holdout.jsonl --prompt prompt.txt --labels bid,skip --positive bid \
    --model <model-id> --repeats 3 --out report.md
```

Iterate on `splits/dev.jsonl`; open the held-out set only to confirm a change.

## Offline demo

```bash
python examples/job_triage/demo.py
```

The demo uses a fictional dataset of 160 freelance job posts with a human bid/skip decision
and reason, and stand-in "models" so it runs with no API key. It shows:

- prompt v1 (bids on any skill match): precision 47%, recall 100%
- prompt v2 (also skips low budgets and unverified clients): precision 73%, recall 100%
- the report then shows every remaining error comes from one reason,
  `too_much_competition`, which tells you exactly what v3 should handle
  ([sample report](examples/job_triage/report_v2.md))
- draft checks catching banned phrases, a too-short draft and a price below the floor
- a judge calibrated against 24 human labels: TPR 100%, TNR 89%

## Library use

```python
from llmeval import load, stratified_split, run_prompt, build_report
from llmeval.providers import AnthropicProvider

dev, holdout = stratified_split(load("decisions.csv"), holdout_frac=0.2)
res = run_prompt(holdout, open("prompt.txt").read(), AnthropicProvider(), ["bid", "skip"],
                 model="<model-id>", repeats=3)
print(build_report(holdout, res.decisions, positive="bid"))
```

Any other model works through `FunctionProvider(lambda prompt: ...)`.

## Practices this encodes

- Compare against **human decisions on held-out data**, never against the previous prompt's output.
- A change smaller than the **run-to-run spread** is noise.
- Look at errors **by reason category**: one aggregate score hides where the prompt is wrong.
- Use **code for rules with a definite answer**, a judge only for real judgement calls, and
  calibrate the judge on drafts its few-shot examples were not taken from.

## Tests

```bash
pytest
```

Apache 2.0 licensed. Author: Dhaval Mayatra.
