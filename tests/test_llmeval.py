import json

import pytest

from llmeval import (Example, binary_scores, build_report, calibrate, disagreements_by_category,
                     from_config, load, parse_label, run_checks, run_prompt, stratified_split)
from llmeval.metrics import bootstrap_ci, run_to_run_spread
from llmeval.providers import FunctionProvider


def ex(i, label, cat="c"):
    return Example(id=f"e{i}", text=f"text {i}", label=label, category=cat)


def test_load_csv_and_jsonl(tmp_path):
    csv_p = tmp_path / "d.csv"
    csv_p.write_text("id,text,label,category,extra\n1,hello,BID,fit,x\n2,bye,skip,low,y\n")
    rows = load(csv_p)
    assert rows[0].label == "bid" and rows[0].meta == {"extra": "x"}
    jl = tmp_path / "d.jsonl"
    jl.write_text("\n".join(json.dumps({"id": i, "text": "t", "label": "skip"}) for i in "ab"))
    assert [r.id for r in load(jl)] == ["a", "b"]


def test_load_rejects_duplicates_and_missing(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,text,label\n1,a,bid\n1,b,skip\n")
    with pytest.raises(ValueError, match="duplicate"):
        load(p)
    p.write_text("id,text,label\n1,,bid\n")
    with pytest.raises(ValueError, match="missing"):
        load(p)


def test_split_is_stratified_disjoint_and_deterministic():
    data = [ex(i, "bid" if i % 4 == 0 else "skip", "a" if i % 2 else "b") for i in range(100)]
    dev, hold = stratified_split(data, 0.2, seed=1)
    assert len(dev) + len(hold) == 100
    assert not {e.id for e in dev} & {e.id for e in hold}
    assert {(e.label, e.category) for e in hold} == {(e.label, e.category) for e in data}
    assert stratified_split(data, 0.2, seed=1) == (dev, hold)


def test_small_groups_still_reach_holdout():
    data = [ex(i, "bid", "rare") for i in range(3)] + [ex(i + 3, "skip") for i in range(40)]
    _, hold = stratified_split(data, 0.1)
    assert any(e.category == "rare" for e in hold)


def test_binary_scores_and_confusion():
    s = binary_scores(["bid", "bid", "skip", "skip"], ["bid", "skip", "bid", "skip"], "bid")
    assert (s.tp, s.fp, s.fn, s.tn) == (1, 1, 1, 1)
    assert s.precision == s.recall == s.f1 == s.accuracy == 0.5


def test_disagreements_sorted_worst_first():
    rows = disagreements_by_category(["s", "s", "b", "b"], ["b", "b", "b", "s"], ["low", "low", "fit", "fit"])
    assert rows[0][:3] == ("low", 2, 2)


def test_bootstrap_and_spread():
    h = ["bid"] * 10 + ["skip"] * 10
    lo, hi = bootstrap_ci(h, h, "bid")
    assert lo == hi == 1.0
    assert run_to_run_spread([h, ["skip"] * 20], h, "bid") == (0.0, 1.0)


@pytest.mark.parametrize("out,want", [
    ("DECISION: skip", "skip"), ("Reasoning... I would bid on this.", "bid"),
    ("skip it, though bid is tempting", "skip"), ("no idea", "unparsed"),
    ("decision = BID", "bid"),
])
def test_parse_label(out, want):
    assert parse_label(out, ["bid", "skip"]) == want


def test_run_prompt_uses_cache(tmp_path):
    calls = []

    def fn(p):
        calls.append(p)
        return "DECISION: bid"

    data = [ex(1, "bid"), ex(2, "skip")]
    prov = FunctionProvider(fn, "f")
    r1 = run_prompt(data, "Q: {text}", prov, ["bid", "skip"], cache_dir=tmp_path)
    r2 = run_prompt(data, "Q: {text}", prov, ["bid", "skip"], cache_dir=tmp_path)
    assert r1.calls == 2 and r2.calls == 0 and r2.cache_hits == 2 and len(calls) == 2
    r3 = run_prompt(data, "Q: {text}", prov, ["bid", "skip"], cache_dir=tmp_path, repeats=2)
    assert r3.calls == 2 and r3.cache_hits == 2  # repeat 0 cached, repeat 1 is fresh


def test_run_prompt_requires_placeholder():
    with pytest.raises(ValueError):
        run_prompt([ex(1, "bid")], "no slot", FunctionProvider(str), ["bid"], cache_dir=None)


def test_checks():
    rules = from_config({"banned_phrases": ["ninja"], "min_words": 3, "max_words": 10, "price_floor": 300})
    good = run_checks("Fixed price $450 for the eval", rules)
    assert all(r.passed for r in good)
    bad = {r.name: r for r in run_checks("Ninja, $150", rules)}
    assert not bad["banned_phrases"].passed and not bad["price_floor"].passed
    assert not bad["word_count"].passed
    assert not run_checks("no price at all here", rules)[2].passed


def test_calibrate_separates_tpr_and_tnr():
    always_pass = calibrate([True, True, False, False], [True, True, True, True])
    assert always_pass.tpr == 1.0 and always_pass.tnr == 0.0 and not always_pass.trustworthy()
    c = calibrate([True] * 12 + [False] * 12, [True] * 12 + [False] * 11 + [None])
    assert c.unparsed == 1 and not c.trustworthy()


def test_report_contains_key_sections():
    data = [ex(1, "bid", "fit"), ex(2, "skip", "low"), ex(3, "skip", "low")]
    md = build_report(data, [["bid", "bid", "skip"], ["bid", "skip", "skip"]], "bid")
    for part in ("Precision", "Confusion matrix", "low", "repeated runs", "e2"):
        assert part in md
