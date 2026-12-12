"""
Judge-independent check on the evaluation. No LLM involved.

For every labeled case: which dataset columns does YOUR root-cause label name,
and which does the AI's root cause name? "Overlap" = at least one column in common.

This is a LENIENT measure (naming the same feature is necessary but not
sufficient for the same reasoning), so read it as an upper bound next to the
judge's stricter verdicts. Its value is that it cannot be flattered by Gemini
grading Gemini, and its disagreements with the judge show you where to look.

Run from project root:  python3 scripts/feature_overlap.py
Writes eval/feature_overlap.json and eval/feature_overlap.md
"""
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.eval_stats import wilson_interval
from src import registry


def normalise(text: str) -> str:
    """lower-case, underscores and runs of whitespace become single spaces"""
    return re.sub(r"[_\s]+", " ", str(text).lower()).strip()


def mentioned_features(text: str, features) -> list:
    """Column names that appear in `text` as whole words (case/underscore-insensitive)."""
    t = normalise(text)
    found = []
    for f in features:
        pat = r"(?<![a-z0-9])" + re.escape(normalise(f)) + r"(?![a-z0-9])"
        if re.search(pat, t):
            found.append(f)
    return found


def analyse(results: dict, dataset: list, columns_by_model: dict) -> dict:
    """Compute feature-overlap rates and judge disagreements across eval cases."""
    by_case = {d["case_id"]: d for d in results.get("detailed", [])}
    rows = []
    for case in dataset:
        d = by_case.get(case["case_id"])
        if d is None:  # errored case: there is no AI text to compare
            continue
        cols = columns_by_model[case["model"]]
        human = mentioned_features(case["human_root_cause"], cols)
        ai = mentioned_features(d["ai_root_cause"], cols)
        try:
            split = registry.split_of(case["model"])
        except KeyError:
            split = "other"
        rows.append(
            {
                "case_id": case["case_id"],
                "model": case["model"],
                "split": split,
                "human_features": human,
                "ai_features": ai,
                "scorable": bool(human),  # label names at least one real column
                "overlap": bool(set(human) & set(ai)),
                "judge": d.get("match_label"),
            }
        )

    def rate(sub):
        n = len(sub)
        k = sum(r["overlap"] for r in sub)
        lo, hi = wilson_interval(k, n)
        return {
            "cases": n,
            "overlap": k,
            "rate": round(k / n, 3) if n else 0.0,
            "ci_low": round(lo, 3),
            "ci_high": round(hi, 3),
        }

    scorable = [r for r in rows if r["scorable"]]
    out = {
        "unscorable_cases": [r["case_id"] for r in rows if not r["scorable"]],
        "overall": rate(scorable),
        "by_split": {
            s: rate([r for r in scorable if r["split"] == s])
            for s in ("dev", "heldout")
            if any(r["split"] == s for r in scorable)
        },
        "by_model": {},
        "judge_vs_overlap": {
            "judge_yes_overlap_yes": 0,
            "judge_yes_overlap_no": 0,
            "judge_no_overlap_yes": 0,
            "judge_no_overlap_no": 0,
        },
        "disagreements": [],
    }
    for key in registry.KEYS:
        sub = [r for r in scorable if r["model"] == key]
        if sub:
            out["by_model"][key] = rate(sub)
    for r in scorable:
        judge_yes = r["judge"] in ("MATCH", "PARTIAL")
        k = f"judge_{'yes' if judge_yes else 'no'}_overlap_{'yes' if r['overlap'] else 'no'}"
        out["judge_vs_overlap"][k] += 1
        if judge_yes != r["overlap"]:
            out["disagreements"].append(r)
    return out


def to_markdown(a: dict) -> str:
    """Format feature-overlap analysis as markdown tables."""
    pct = lambda x: f"{x * 100:.0f}%"
    o = a["overall"]
    lines = [
        "### Feature-overlap check (no LLM judge)",
        "",
        "Share of labeled cases where the AI's root cause names at least one of the same dataset columns as my label.",
        "",
        "| Group | Cases | Overlap | Rate (95% CI) |",
        "|---|---|---|---|",
        f"| **All** | {o['cases']} | {o['overlap']} | **{pct(o['rate'])}** ({pct(o['ci_low'])}–{pct(o['ci_high'])}) |",
    ]
    for s, g in a["by_split"].items():
        lines.append(
            f"| {s} | {g['cases']} | {g['overlap']} | {pct(g['rate'])} ({pct(g['ci_low'])}–{pct(g['ci_high'])}) |"
        )
    jv = a["judge_vs_overlap"]
    lines += [
        "",
        "### Judge vs. feature overlap",
        "",
        "| | Overlap: yes | Overlap: no |",
        "|---|---|---|",
        f"| **Judge: MATCH/PARTIAL** | {jv['judge_yes_overlap_yes']} | {jv['judge_yes_overlap_no']} |",
        f"| **Judge: NO_MATCH** | {jv['judge_no_overlap_yes']} | {jv['judge_no_overlap_no']} |",
        "",
    ]
    if a["unscorable_cases"]:
        lines.append(
            f"_{len(a['unscorable_cases'])} case(s) excluded: the human label names no dataset column ({', '.join(a['unscorable_cases'])})._"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    with open("eval/results.json") as f:
        results = json.load(f)
    with open("eval/eval_dataset.json") as f:
        dataset = json.load(f)
    cols = {}
    for key in {c["model"] for c in dataset}:
        header = pd.read_csv(registry.csv_path(key), nrows=0).columns
        cols[key] = [c for c in header if c not in ("predicted", "actual")]

    a = analyse(results, dataset, cols)
    with open("eval/feature_overlap.json", "w") as f:
        json.dump(a, f, indent=2)
    md = to_markdown(a)
    with open("eval/feature_overlap.md", "w") as f:
        f.write(md)
    print(md)

    if a["disagreements"]:
        print("\nCases where the judge and the feature check disagree — read these yourself:\n")
        for r in a["disagreements"]:
            print(
                f"  {r['case_id']:<18} judge={r['judge']:<9} overlap={r['overlap']}"
                f"   human->{r['human_features']}  ai->{r['ai_features']}"
            )
    print("\nSaved eval/feature_overlap.json and eval/feature_overlap.md")
