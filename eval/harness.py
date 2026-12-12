"""
Eval harness for Agent 3 — google-genai SDK version.

Gemini free tier = 15 req/min.
Each eval case = 3 Gemini calls. Sleep 4s between cases = 12/min = safe.
20 cases takes ~5 minutes total.

Usage:
    from eval.harness import run_full_eval, make_judge_client
    client = make_judge_client()
    results = run_full_eval("eval/eval_dataset.json", app, client)
"""
import json
import logging
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
logger = logging.getLogger(__name__)

JUDGE_MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
]
_resolved_judge_model = None


def make_judge_client():
    """Creates Gemini client for judge tasks. Call once, reuse."""
    return genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=types.HttpOptions(timeout=30000),
    )


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")
        end = -1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[1:end]).strip()
    return text


def _call_with_fallback(client, prompt: str, max_output_tokens: int, json_mode: bool) -> str:
    global _resolved_judge_model
    candidates = list(
        dict.fromkeys(
            ([_resolved_judge_model] if _resolved_judge_model else []) + JUDGE_MODELS
        )
    )
    last_err = None
    for model_name in candidates:
        try:
            config_kwargs = dict(
                temperature=0.0,
                max_output_tokens=max_output_tokens,
            )
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"
            if "lite" not in model_name:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_budget=0
                )
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            _resolved_judge_model = model_name
            return _strip_fences(response.text)
        except Exception as e:
            last_err = e
            msg = str(e)
            if any(
                code in msg
                for code in (
                    "502",
                    "503",
                    "504",
                    "429",
                    "404",
                    "400",
                    "Bad Gateway",
                    "UNAVAILABLE",
                    "DEADLINE_EXCEEDED",
                    "INVALID_ARGUMENT",
                    "timed out",
                    "timeout",
                )
            ):
                logger.warning(f"Judge model {model_name} unavailable, trying fallback...")
                time.sleep(1)
                continue
            raise
    raise last_err


def _call_gemini_text(client, prompt: str) -> str:
    """Calls Gemini, returns plain text. Strips markdown fences."""
    return _call_with_fallback(client, prompt, max_output_tokens=128, json_mode=False)


def _call_gemini_json(client, prompt: str) -> str:
    """Calls Gemini with JSON output mode. Returns raw JSON string."""
    return _call_with_fallback(client, prompt, max_output_tokens=512, json_mode=True)


def score_root_cause_match(ai_root_cause, human_root_cause, client) -> float:
    """
    Gemini-as-judge: scores match between AI and human root cause.
    Returns: 1.0=MATCH, 0.5=PARTIAL, 0.0=NO_MATCH
    """
    prompt = f"""Does the AI root cause correctly identify the same primary
failure driver as the human expert root cause?

HUMAN EXPERT ROOT CAUSE:
{human_root_cause}

AI GENERATED ROOT CAUSE:
{ai_root_cause}

Rules:
- MATCH:    Same primary feature AND reasoning directionally correct
- PARTIAL:  Correct feature named BUT reasoning incomplete
- NO_MATCH: Different feature OR fundamentally wrong reasoning

Respond with ONLY one word: MATCH or PARTIAL or NO_MATCH"""

    try:
        text = _call_gemini_text(client, prompt).upper()
        verdict = text.split()[0].rstrip(".,!") if text else "NO_MATCH"
        return {"MATCH": 1.0, "PARTIAL": 0.5, "NO_MATCH": 0.0}.get(verdict, 0.0)
    except Exception as e:
        logger.warning(f"score_root_cause_match failed: {e}")
        return 0.0


def llm_judge(report, human_root_cause, client) -> dict:
    """
    Scores report on correctness, specificity, actionability (0-10).
    This is the Gemini-as-judge pattern — a key differentiator for your project.
    """
    prompt = f"""Score this AI-generated ML failure analysis report.

HUMAN EXPERT ROOT CAUSE (ground truth):
{human_root_cause}

AI REPORT ROOT CAUSE:
{report.get('root_cause', '')}

AI RECOMMENDATIONS:
{json.dumps(report.get('recommendations', []))}

Score each 0-10:
- correctness:    Same root cause as expert? (0=wrong, 10=exact)
- specificity:    Cites specific feature names/values? (0=vague, 10=precise)
- actionability:  Recommendations concrete + implementable? (0=useless, 10=actionable)

Return ONLY this JSON:
{{"correctness": 0, "specificity": 0, "actionability": 0, "overall": 0}}"""

    try:
        raw = _call_gemini_json(client, prompt)
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"llm_judge failed: {e}")
        return {
            "correctness": 0,
            "specificity": 0,
            "actionability": 0,
            "overall": 0,
        }


def run_full_eval(eval_dataset_path, app, judge_client, verbose=True) -> dict:
    """
    Runs the complete evaluation pipeline on all 20 eval cases.

    For each case:
      1. Runs full 3-agent LangGraph pipeline
      2. Scores Agent 3 report vs human ground truth (match score)
      3. Runs Gemini-as-judge scoring (correctness/specificity/actionability)
    """
    from src.graph import make_initial_state

    with open(eval_dataset_path) as f:
        eval_cases = json.load(f)

    match_scores = []
    judge_scores = []
    detailed = []
    errors = []

    for i, case in enumerate(eval_cases):
        case_id = case["case_id"]
        model_name = case["model_name"]
        model_key = case["model"]

        if verbose:
            print(f"  [{i+1:2d}/{len(eval_cases)}] {case_id} — ", end="", flush=True)

        try:
            state = make_initial_state(
                model_path=f"models/{model_key}_rf.pkl",
                csv_path=f"data/mispredictions/{model_key}_wrong.csv",
                model_name=model_name,
            )
            result = app.invoke(state)

            if result.get("error"):
                raise Exception(f"Pipeline: {result['error']}")

            report = result.get("report_output", {})
            if report.get("error"):
                raise Exception(f"Reporter: {report['error']}")

            ai_root_cause = report.get("root_cause", "")
            human_root_cause = case["human_root_cause"]

            match = score_root_cause_match(
                ai_root_cause, human_root_cause, judge_client
            )
            judge = llm_judge(report, human_root_cause, judge_client)
            match_scores.append(match)
            judge_scores.append(judge)

            label = {1.0: "MATCH", 0.5: "PARTIAL", 0.0: "NO_MATCH"}[match]
            if verbose:
                print(
                    f"{label}  correct={judge.get('correctness', 0)}/10  "
                    f"specific={judge.get('specificity', 0)}/10"
                )

            detailed.append(
                {
                    "case_id": case_id,
                    "model": model_key,
                    "match_score": match,
                    "match_label": label,
                    "judge": judge,
                    "human_root_cause": human_root_cause,
                    "ai_root_cause": ai_root_cause,
                    "ai_severity": report.get("severity"),
                    "ai_confidence": report.get("confidence"),
                }
            )

        except Exception as e:
            err = str(e)
            logger.error(f"Case {case_id} failed: {err}")
            if verbose:
                print(f"ERROR: {err}")
            errors.append({"case_id": case_id, "error": err})
            match_scores.append(0.0)
            judge_scores.append(
                {
                    "correctness": 0,
                    "specificity": 0,
                    "actionability": 0,
                    "overall": 0,
                }
            )

        # CRITICAL: respect 15 req/min free tier limit
        # 3 Gemini calls per case x 4s sleep = safely under limit
        time.sleep(4)

    total = len(eval_cases)
    full_matches = sum(1 for s in match_scores if s == 1.0)
    partial_matches = sum(1 for s in match_scores if s == 0.5)
    precision = full_matches / total if total > 0 else 0.0
    partial_prec = sum(match_scores) / total if total > 0 else 0.0
    n = max(len(judge_scores), 1)
    avg_c = sum(j.get("correctness", 0) for j in judge_scores) / n
    avg_s = sum(j.get("specificity", 0) for j in judge_scores) / n
    avg_a = sum(j.get("actionability", 0) for j in judge_scores) / n

    return {
        "total": total,
        "full_matches": full_matches,
        "partial_matches": partial_matches,
        "precision": round(precision, 3),
        "partial_precision": round(partial_prec, 3),
        "avg_correctness": round(avg_c, 1),
        "avg_specificity": round(avg_s, 1),
        "avg_actionability": round(avg_a, 1),
        "errors": errors,
        "detailed": detailed,
    }
