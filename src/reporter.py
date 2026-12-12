"""
Agent 3: Report Writer — Google Gemini (google-genai SDK, FREE tier)

Free tier: 1500 requests/day, 15 req/min. No card required.
Get API key: aistudio.google.com -> Get API key

PROMPT ITERATION LOG:
  v1: initial prompt — 10% exact match (2/20); root_cause cited only #1 feature and missed secondary interacting SHAP features (#2/#3) and CF flip directions
  v2: pass all 5 failure_patterns + 5 CF examples; synthesize primary + interacting top features
  v3: enforce plain directional ML failure mechanics (false negatives vs false positives, overriding secondary features) without vague jargon
  v4: capture bidirectional CF/range mechanics (primary feature pushing errors AND secondary/opposite-range values overriding it)
  v5: lower temperature to 0.1, retry once on JSONDecodeError, and require explicit low/favorable (false negative) vs high/severe (false positive) directional clarity -> 65.0% exact match (13/20), 70.0% partial precision, 0 errors (FINAL)
"""
import json
import logging
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.counterfactual import cf_to_sentence

load_dotenv()
logger = logging.getLogger(__name__)

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
FALLBACK_MODELS = [PRIMARY_MODEL, "gemini-flash-lite-latest", "gemini-3.5-flash"]
_RESOLVED_MODEL = None

SYSTEM_PROMPT = """You are an expert ML failure analyst. You receive structured
data about a machine learning model's mispredictions and produce a precise,
actionable autopsy report.

RULES YOU MUST FOLLOW:
1. Always cite the SPECIFIC exact column/feature name (e.g. "MonthlyCharges",
   "Contract", "V14", "loan_grade" — never generic descriptions like "a billing feature")
   when stating root cause.
2. Severity must be one of: HIGH / MEDIUM / LOW
   - HIGH:   failure_rate > 30% in top pattern
   - MEDIUM: failure_rate 10-30%
   - LOW:    failure_rate < 10%
   Example: 83% failure rate -> HIGH, 20% -> MEDIUM, 5% -> LOW
3. Recommendations must be concrete and implementation-specific, citing actual
   feature names and numeric thresholds/percentages from the data.
   BAD:  "Collect more data"
   GOOD: "Collect 500+ samples for customers with tenure < 6 months
          and MonthlyCharges > $70 — current failure rate is 45%"
4. executive_summary MUST be exactly 2 sentences. Count them.
5. root_cause must be 2 clear, direct sentences that:
   - Start with the #1 primary exact feature and explicitly name the #2 and #3
     top features from TOP FAILURE-DRIVING FEATURES and COUNTERFACTUAL EVIDENCE.
   - Explain both failure directions visible in the ranges and counterfactuals:
     (a) how favorable/moderate primary values or protective secondary features
     (e.g. lower numerical risk tiers, longer tenure/security add-ons, or
     moderate feature values) pull predictions toward class 0 (safe/no-churn/
     non-fraud) and miss true positives (false negatives), AND (b) how severe
     primary values or opposing counterfactual shifts push toward class 1
     (default/churn/fraud) and cause false positives or get overridden.
   - Never mislabel small numeric intervals (e.g. (-0.005, 1.0]) as "high",
     and avoid vague phrases like "incorrect confidence levels" or "latent
     representations".
6. counterfactual_insight must reference median_pct_change: the median size of the
   change (as a % of a feature's observed range) that flipped a wrong prediction.
   About 10% or less means the model is brittle; a large value means it is robust.
   If median_pct_change is n/a, say that no counterfactual was found.
7. Set confidence between 0.75-0.95 for clear consistent evidence, or 0.4-0.65
   for mixed signals. Never leave confidence at 0.0 when evidence is present.
8. Return ONLY valid JSON — no markdown, no backticks, no explanation.
   First character MUST be { and last MUST be }

OUTPUT SCHEMA:
{
  "severity": "HIGH or MEDIUM or LOW",
  "executive_summary": "Sentence 1. Sentence 2.",
  "root_cause": "1-2 sentences. Name the exact feature. Explain why.",
  "failure_patterns": [
    "Pattern 1: feature + range + failure rate",
    "Pattern 2: ..."
  ],
  "counterfactual_insight": "1 sentence referencing median_pct_change.",
  "recommendations": [
    "Specific actionable recommendation 1",
    "Specific actionable recommendation 2",
    "Specific actionable recommendation 3"
  ],
  "confidence": 0.75
}"""


class ReportWriterPipeline:
    """Agent 3 pipeline that synthesizes Agent 1 + Agent 2 outputs via Gemini."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. "
                "Get a free key at aistudio.google.com. "
                "Add to .env: GEMINI_API_KEY=AIza-your-key-here"
            )
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=30000),
        )
        self._resolved_model = None

    def run(
        self,
        investigator_output: dict,
        counterfactual_output: dict,
        model_name: str = "Unknown Model",
    ) -> dict:
        raw = ""
        last_json_err = None
        try:
            user_prompt = self._build_prompt(
                investigator_output, counterfactual_output, model_name
            )

            logger.info(f"[Agent 3] Calling Gemini for {model_name}...")

            for attempt in range(2):
                response, used_model = self._generate_with_fallback(user_prompt)
                raw = (response.text or "").strip()
                raw = self._strip_markdown(raw)
                try:
                    report = json.loads(raw)
                    break
                except json.JSONDecodeError as je:
                    last_json_err = je
                    if attempt == 0:
                        logger.warning(f"[Agent 3] JSON parse retry after error: {je}")
                        continue
                    raise last_json_err

            report["agent"] = "reporter"
            report["version"] = "1.0"
            report["model_name"] = model_name
            report["llm_model"] = used_model

            logger.info(
                f"[Agent 3] Complete — severity={report.get('severity')}, "
                f"confidence={report.get('confidence')}, model={used_model}"
            )
            return report

        except json.JSONDecodeError as e:
            raw_preview = raw[:300] if raw else "N/A"
            logger.error(f"[Agent 3] JSON error: {e}\nRaw: {raw_preview}")
            return self._error_result(model_name, f"JSON parse error: {e}")
        except Exception as e:
            logger.error(f"[Agent 3] Failed: {e}")
            return self._error_result(model_name, str(e))

    def _generate_with_fallback(self, user_prompt: str):
        """Try primary Gemini alias first, falling back on transient 503/429/404."""
        global _RESOLVED_MODEL
        active = self._resolved_model or _RESOLVED_MODEL
        candidates = list(
            dict.fromkeys(([active] if active else []) + FALLBACK_MODELS)
        )
        last_err = None
        for model_name in candidates:
            try:
                config_kwargs = dict(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                    max_output_tokens=4096,
                    response_mime_type="application/json",
                )
                if "lite" not in model_name:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_budget=0
                    )
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                self._resolved_model = model_name
                _RESOLVED_MODEL = model_name
                return response, model_name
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
                    logger.warning(
                        f"[Agent 3] Model {model_name} unavailable ({msg[:80]}), trying fallback..."
                    )
                    time.sleep(1)
                    continue
                raise
        raise last_err

    def _strip_markdown(self, text: str) -> str:
        """Strip ```json ... ``` fences Gemini sometimes adds."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            end = -1 if lines[-1].strip() == "```" else len(lines)
            text = "\n".join(lines[1:end]).strip()
        return text

    def _build_prompt(self, inv: dict, cf: dict, model_name: str) -> str:
        top_feats = inv.get("top_features", [])
        feats_text = "\n".join(
            f"  - {f['feature']}: mean |SHAP| = {f['mean_abs_shap']}"
            for f in top_feats
        ) or "  No features available."

        patterns = inv.get("failure_patterns", [])
        patterns_text = "\n".join(
            f"  - {p['feature']} in {p['range']}: "
            f"{p['failure_count']} failures ({p['failure_rate']*100:.1f}%)"
            for p in patterns[:5]
        ) or "  No patterns identified."

        cf_examples = cf.get("examples", [])[:5]
        cf_text = "\n".join(
            f"  - {cf_to_sentence(ex)}" for ex in cf_examples
        ) or "  No counterfactuals found."
        median = cf.get("median_pct_change")
        median_text = (
            f"{median}% of the feature's range"
            if median is not None
            else "n/a (no counterfactual found)"
        )
        brittleness = cf.get("brittleness", "unknown")

        return f"""Analyse this ML model failure data and produce a JSON report.

MODEL NAME: {model_name}
TOTAL FAILURES: {inv.get('total_failures', 0)}

TOP FAILURE-DRIVING FEATURES (mean |SHAP| across all failures):
{feats_text}

FAILURE PATTERNS (feature ranges with highest failure rates):
{patterns_text}

COUNTERFACTUAL EVIDENCE (minimum changes that flip predictions):
{cf_text}

MEDIAN CHANGE NEEDED TO FLIP A WRONG PREDICTION: {median_text} (assessed as: {brittleness})
CF SUCCESS RATE: {cf.get('success_rate', 0) * 100:.0f}%

Return ONLY the JSON object. No markdown. No explanation."""

    def _error_result(self, model_name: str, error: str) -> dict:
        return {
            "agent": "reporter",
            "version": "1.0",
            "model_name": model_name,
            "error": error,
            "severity": "UNKNOWN",
            "executive_summary": "",
            "root_cause": "",
            "failure_patterns": [],
            "counterfactual_insight": "",
            "recommendations": [],
            "confidence": 0.0,
        }
