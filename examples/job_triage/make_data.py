"""Generate the synthetic job-triage dataset used by the demo (deterministic, fictional)."""

import csv
import random
from pathlib import Path

rng = random.Random(42)

FIT_SKILLS = ["MLOps pipeline on Kubernetes", "LLM evaluation harness", "RAG over internal docs",
              "computer vision defect detection", "Airflow migration", "model serving on SageMaker"]
OFF_SKILLS = ["Shopify theme tweaks", "logo design", "WordPress plugin fix", "bookkeeping in Xero",
              "TikTok video editing", "Flutter UI screens"]

SKIP_CASES = {
    "budget_too_low": lambda: (rng.choice(FIT_SKILLS), rng.choice([20, 40, 60, 80]), "good"),
    "outside_skills": lambda: (rng.choice(OFF_SKILLS), rng.choice([400, 900, 1500]), "good"),
    "client_red_flags": lambda: (rng.choice(FIT_SKILLS), rng.choice([500, 1200]), "bad"),
    "too_much_competition": lambda: (rng.choice(FIT_SKILLS), rng.choice([600, 1000]), "crowded"),
}
BID_CASES = {
    "strong_fit": lambda: (rng.choice(FIT_SKILLS), rng.choice([800, 1500, 3000]), "good"),
    "niche_match": lambda: (rng.choice(FIT_SKILLS[:2]), rng.choice([450, 700]), "good"),
}

CLIENT = {
    "good": "Client: payment verified, 4.9 rating, 30 hires. Proposals: 8.",
    "bad": "Client: payment not verified, 2.1 rating, asks for free sample work. Proposals: 6.",
    "crowded": "Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.",
}


def post(skill: str, budget: int, client: str) -> str:
    return f"Need help with {skill}. Fixed budget ${budget}. {CLIENT[client]}"


rows = []
plan = [("skip", c, 25) for c in SKIP_CASES] + [("bid", c, 30) for c in BID_CASES]
for label, cat, n in plan:
    gen = SKIP_CASES.get(cat) or BID_CASES[cat]
    for _ in range(n):
        skill, budget, client = gen()
        rows.append({"label": label, "category": cat, "text": post(skill, budget, client)})
rng.shuffle(rows)

out = Path(__file__).with_name("jobs.csv")
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "text", "label", "category"])
    w.writeheader()
    for i, r in enumerate(rows, 1):
        w.writerow({"id": f"job-{i:03d}", **r})
print(f"wrote {len(rows)} rows to {out}")
