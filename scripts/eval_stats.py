"""
Turns eval/results.json into honest, README-ready numbers:
  - overall precision with a 95% Wilson confidence interval
  - dev (3 original models) vs held-out (5 Week 7 models) split
  - per-model breakdown
  - average Gemini-judge scores

Run from project root:  python3 scripts/eval_stats.py
Writes eval/summary.json and eval/summary.md (paste the tables into the README).
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import registry


def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion k/n. Returns (low, high)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _group_stats(rows):
    n = len(rows)
    full = sum(1 for r in rows if r["score"] == 1.0)
    partial = sum(1 for r in rows if r["score"] == 0.5)
    lo, hi = wilson_interval(full, n)
    judged = [r["judge"] for r in rows if r["judge"]]

    def avg(key):
        return round(sum(j.get(key, 0) for j in judged) / len(judged), 1) if judged else None

    return {
        "cases": n,
        "full": full,
        "partial": partial,
        "none": n - full - partial,
        "precision": round(full / n, 3) if n else 0.0,
        "ci_low": round(lo, 3),
        "ci_high": round(hi, 3),
        "weighted_score": round((full + 0.5 * partial) / n, 3) if n else 0.0,
        "avg_correctness": avg("correctness"),
        "avg_specificity": avg("specificity"),
        "avg_actionability": avg("actionability"),
    }


def summarize(results: dict, dataset: list) -> dict:
    """Compute overall, split-level, and per-model summary statistics."""
    by_case = {d["case_id"]: d for d in results.get("detailed", [])}
    errored = {e["case_id"] for e in results.get("errors", [])}

    rows = []
    for case in dataset:
        d = by_case.get(case["case_id"])
        try:
            split = registry.split_of(case["model"])
        except KeyError:
            split = "other"
        rows.append(
            {
                "case_id": case["case_id"],
                "model": case["model"],
                "split": split,
                "score": d["match_score"] if d else 0.0,  # errored cases count as misses
                "judge": d["judge"] if d else None,
                "errored": case["case_id"] in errored or d is None,
            }
        )

    summary = {
        "overall": _group_stats(rows),
        "by_split": {},
        "by_model": {},
        "errored_cases": [r["case_id"] for r in rows if r["errored"]],
    }
    for split in ("dev", "heldout"):
        sub = [r for r in rows if r["split"] == split]
        if sub:
            summary["by_split"][split] = _group_stats(sub)
    for key in registry.KEYS:
        sub = [r for r in rows if r["model"] == key]
        if sub:
            summary["by_model"][key] = {
                **_group_stats(sub),
                "split": registry.split_of(key),
            }
    return summary


def _pct(x):
    return f"{x * 100:.0f}%"


def to_markdown(s: dict) -> str:
    """Format summary statistics into README-ready markdown tables."""
    o = s["overall"]
    lines = [
        "### Agreement with human root-cause labels",
        "",
        "| Group | Cases | Full match | Precision (95% CI) | Weighted score |",
        "|---|---|---|---|---|",
        f"| **All** | {o['cases']} | {o['full']} | **{_pct(o['precision'])}** ({_pct(o['ci_low'])}–{_pct(o['ci_high'])}) | {_pct(o['weighted_score'])} |",
    ]
    names = {
        "dev": "Dev — 3 models (used to tune the prompt)",
        "heldout": "Held-out — 5 models (labeled blind, never tuned on)",
    }
    for split in ("dev", "heldout"):
        g = s["by_split"].get(split)
        if g:
            lines.append(
                f"| {names[split]} | {g['cases']} | {g['full']} | {_pct(g['precision'])} ({_pct(g['ci_low'])}–{_pct(g['ci_high'])}) | {_pct(g['weighted_score'])} |"
            )
    lines += [
        "",
        "### Per model",
        "",
        "| Model | Split | Cases | Match | Partial | No match | Precision |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, g in s["by_model"].items():
        lines.append(
            f"| {registry.get(key)['name']} | {g['split']} | {g['cases']} | {g['full']} | {g['partial']} | {g['none']} | {_pct(g['precision'])} |"
        )
    lines += [
        "",
        "### Gemini-judge scores (0–10, mean)",
        "",
        "| Correctness | Specificity | Actionability |",
        "|---|---|---|",
        f"| {o['avg_correctness']} | {o['avg_specificity']} | {o['avg_actionability']} |",
        "",
    ]
    if s["errored_cases"]:
        lines.append(
            f"_{len(s['errored_cases'])} case(s) errored and are counted as misses: {', '.join(s['errored_cases'])}_"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    with open("eval/results.json") as f:
        results = json.load(f)
    with open("eval/eval_dataset.json") as f:
        dataset = json.load(f)

    summary = summarize(results, dataset)
    with open("eval/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    md = to_markdown(summary)
    with open("eval/summary.md", "w") as f:
        f.write(md)
    print(md)
    print("\nSaved eval/summary.json and eval/summary.md")
