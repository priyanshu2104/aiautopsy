"""
Sanity-checks the Gemini judge against YOUR judgement.

Gemini both writes the reports and scores them, so its scores could be
flattering. This shows 10 random cases (human label, AI root cause, the
judge's verdict). You say whether you agree with the verdict; the script
reports your agreement rate — a number worth stating in the README.

Run from project root:  python3 scripts/spot_check_judge.py
"""
import json
import random

with open("eval/results.json") as f:
    results = json.load(f)
detailed = results["detailed"]
random.seed(11)
sample = random.sample(detailed, min(10, len(detailed)))

agree = 0
for n, d in enumerate(sample, 1):
    print(f"\n{'=' * 60}\nCase {n}/{len(sample)}  [{d['case_id']}]")
    print(f"\nHUMAN label : {d['human_root_cause']}")
    print(f"\nAI root cause: {d['ai_root_cause']}")
    print(f"\nJUDGE said  : {d['match_label']}")
    ans = input("Do you agree with the judge? [y/n]: ").strip().lower()
    agree += ans.startswith("y")

print(f"\nYou agreed with the judge on {agree}/{len(sample)} cases.")
print(
    "Put this in the README, e.g.: 'Manual spot-check: author agreed with the "
    f"LLM judge on {agree}/{len(sample)} sampled cases.'"
)
