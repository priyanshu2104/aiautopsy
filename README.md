# 🔬 AI Autopsy

[![CI](https://github.com/priyanshu2104/aiautopsy/actions/workflows/ci.yml/badge.svg)](https://github.com/priyanshu2104/aiautopsy/actions/workflows/ci.yml)

**Three AI agents that investigate *why* a machine-learning model got its predictions wrong — and write the report.**

[Live demo](https://aiautopsy-ui.onrender.com) · [Sample PDF report](docs/sample-report-churn.pdf) · [Demo video](https://drive.google.com/file/d/1zs15GjG6S2MV9PULLbGAlQq-gb7RddHc/view?usp=sharing)

[![Watch the demo video](docs/video-thumb.png)](https://drive.google.com/file/d/1zs15GjG6S2MV9PULLbGAlQq-gb7RddHc/view?usp=sharing)

![Dashboard](docs/dashboard.png)

Give AI Autopsy a trained scikit-learn classifier and the rows it got wrong. It answers three questions:

1. **Which features drive the failures, and where do they cluster?** (SHAP attribution + failure clustering)
2. **How small a change would have flipped a wrong prediction?** (counterfactual search)
3. **What should I do about it?** (an LLM-written root-cause report with recommendations)

The result is a web dashboard and a downloadable PDF.

> The public demo serves pre-computed analyses of **8 public Kaggle datasets**. Uploading your own model is **disabled online** — loading a pickle file executes code — but works when you run the project locally.

## How it works

```mermaid
flowchart LR
    IN["Model .pkl<br/>+ mispredictions CSV"] --> G{{"LangGraph orchestrator<br/>shared AutopsyState"}}
    G --> A1["Agent 1 · Investigator<br/>SHAP attribution<br/>+ failure clustering"]
    A1 -->|top features| A2["Agent 2 · Counterfactual<br/>single-feature perturbation<br/>search (batched)"]
    A2 -->|flip evidence| A3["Agent 3 · Reporter<br/>Gemini → structured JSON"]
    A3 --> API["FastAPI<br/>jobs · results · PDF"]
    API --> UI["React dashboard<br/>live agent progress"]
    API --> PDF["PDF report<br/>Jinja2 + WeasyPrint"]
    DEMO[("Pre-computed demos<br/>demo_results.json")] -.-> API
    EVAL["Eval harness<br/>human labels + Gemini judge"] -.->|scores| A3
```

| Agent | Input | Output |
|---|---|---|
| **1 · Investigator** | model + mispredicted rows | top failure-driving features (mean \|SHAP\|), value ranges where failures concentrate |
| **2 · Counterfactual** | same + Agent 1's top features | smallest single-feature change that flips each wrong prediction; median change as % of the feature's range |
| **3 · Reporter** | Agent 1 + 2 evidence | severity, root cause, recommendations (Gemini, JSON output) |

## Results

### Does the report name the real cause?

I hand-labeled **35 failures across 8 datasets** with the root cause I read from the SHAP output, then measured whether Agent 3's report names the same primary driver (judged by Gemini). The first 20 labels (3 models) were used while tuning the prompt; the other 15 (5 models) were labeled blind and never tuned on.

### Agreement with human root-cause labels

| Group | Cases | Full match | Precision (95% CI) | Weighted score |
|---|---|---|---|---|
| **All** | 35 | 15 | **43%** (28%–59%) | 50% |
| Dev — 3 models (used to tune the prompt) | 20 | 11 | 55% (34%–74%) | 65% |
| Held-out — 5 models (labeled blind, never tuned on) | 15 | 4 | 27% (11%–52%) | 30% |

> *Dev agreement was 65% (13/20) when I first tuned the prompt and 55% (11/20) after later changes to the counterfactual agent. With 20 cases and an LLM in the loop this difference is within sampling noise, and I did not isolate its cause.*

### Per model

| Model | Split | Cases | Match | Partial | No match | Precision |
|---|---|---|---|---|---|---|
| Credit Card Fraud Detector | dev | 6 | 4 | 0 | 2 | 67% |
| Telco Customer Churn Predictor | dev | 7 | 2 | 2 | 3 | 29% |
| Credit Risk Loan Classifier | dev | 7 | 5 | 2 | 0 | 71% |
| Titanic Survival Predictor | heldout | 3 | 0 | 1 | 2 | 0% |
| Heart Failure Mortality Predictor | heldout | 3 | 3 | 0 | 0 | 100% |
| Adult Census Income Classifier | heldout | 3 | 0 | 0 | 3 | 0% |
| Diabetes Risk Classifier | heldout | 3 | 1 | 0 | 2 | 33% |
| Credit Card Default Predictor | heldout | 3 | 0 | 0 | 3 | 0% |

### Gemini-judge scores (0–10, mean)

| Correctness | Specificity | Actionability |
|---|---|---|
| 5.2 | 7.7 | 7.6 |

_Two cases (`fraud_03`, `adult_00`) were re-run with the same pipeline, prompt, and judge after transient Gemini 503/504 API timeouts (`scripts/rerun_errored.py`)._

*Manual spot-check of the judge (`scripts/spot_check_judge.py`, 10 sampled cases): agreed with the judge's verdict on **7/10** cases (2 `NO_MATCH` verdicts on `diabetes_00`/`diabetes_02` were overly strict on range boundaries, and 1 `MATCH` on `diabetes_01` was overly generous).*

### Feature-overlap check (no LLM judge)

Because Gemini grades Gemini, I also ran a judge-independent lexical check (`scripts/feature_overlap.py`) measuring how often Agent 3's root cause names at least one of the same dataset columns as my human label. Feature overlap is a **lenient upper bound** (naming a shared column is necessary but not sufficient for matching the primary driver and directional reasoning, which the stricter LLM judge evaluates):

| Group | Cases | Overlap | Rate (95% CI) |
|---|---|---|---|
| **All** | 35 | 34 | **97%** (86%–100%) |
| Dev (3 models) | 20 | 20 | 100% (84%–100%) |
| Held-out (5 models) | 15 | 14 | 93% (70%–99%) |

Because both my labels and the report draw on the same short list of top SHAP features, this check sits close to its ceiling and cannot distinguish correct from incorrect reasoning; it shows only that the judge's `NO_MATCH` verdicts are rarely cases where the report named an entirely different set of columns. All 20 cases rated `MATCH` or `PARTIAL` by the judge also had column overlap (`20/20`), leaving 14 cases where overlap held without a judge match; I did not manually audit all 14 disagreements.

### Speed

Measured on a local Apple Silicon laptop with SHAP capped at ≤150 sampled mispredicted rows per model (`scripts/benchmark.py --full`):

| Model | Split | Model size | Failures analysed | Agent 1 (SHAP) | Agent 2 (counterfactuals) | Agent 3 (Gemini) | Counterfactuals found | Median change to flip |
|---|---|---|---|---|---|---|---|---|
| Credit Card Fraud Detector | dev | 1.3 MB | 18 | 0.03s | 0.3s | 3.73s | 8/10 (80%) | 35.0% of range |
| Telco Customer Churn Predictor | dev | 17.6 MB | 310 | 2.49s | 0.29s | 1.82s | 6/10 (60%) | 10.0% of range |
| Credit Risk Loan Classifier | dev | 32.3 MB | 422 | 3.78s | 0.3s | 1.85s | 8/10 (80%) | 10.2% of range |
| Titanic Survival Predictor | heldout | 0.3 MB | 52 | 0.07s | 0.29s | 2.54s | 9/10 (90%) | 10.0% of range |
| Heart Failure Mortality Predictor | heldout | 0.1 MB | 18 | 0.03s | 0.29s | 1.59s | 9/10 (90%) | 20.0% of range |
| Adult Census Income Classifier | heldout | 2.1 MB | 806 | 0.73s | 0.3s | 2.11s | 10/10 (100%) | 20.0% of range |
| Diabetes Risk Classifier | heldout | 0.2 MB | 55 | 0.05s | 0.29s | 1.82s | 10/10 (100%) | 20.1% of range |
| Credit Card Default Predictor | heldout | 2.7 MB | 1089 | 1.37s | 0.31s | 1.66s | 7/10 (70%) | 20.0% of range |

### Example

![PDF report](docs/report-pdf.png)

## Run it locally

```bash
git clone https://github.com/priyanshu2104/aiautopsy.git && cd aiautopsy
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your GEMINI_API_KEY (free at aistudio.google.com)

# API (demo mode works immediately; PDF export needs: brew install pango)
uvicorn api.main:app --port 8000

# Frontend
cd frontend && npm install && npm run dev      # http://localhost:5173
```

Reproduce the models: download the Kaggle datasets into `data/raw/`, then `python3 scripts/train_models.py` (fraud, churn, loan) and `python3 scripts/train_new_models.py` (the other five). Re-running `train_models.py` overwrites those models and the eval labels' source rows.

```bash
pytest tests/ -v --ignore=tests/test_reporter.py     # no API key needed
python3 scripts/run_eval.py && python3 scripts/eval_stats.py
python3 scripts/benchmark.py
docker build -t aiautopsy-api .                      # production image
```

## Project structure

```
src/            investigator.py · counterfactual.py · reporter.py · graph.py · pdf_generator.py · registry.py
api/main.py     FastAPI app (jobs, demo mode, PDF endpoint)
frontend/       React + Vite dashboard
eval/           labeled cases, harness, results, summary
scripts/        training, evaluation, benchmark, demo generation, load test
demo/           pre-computed results served by the public site
```

## Design decisions

- **Hand-rolled counterfactual search instead of Alibi.** Alibi pulls in TensorFlow (heavy, version-fragile). A batched perturbation search needs only numpy/pandas, runs in under a second per model, and produces output a person can read ("if X decreased by 9.44 (10.0% of its range)...").
- **LangGraph for orchestration.** Shared typed state, conditional edges (skip Agents 2–3 when there are no failures), and per-node streaming that powers the live progress UI.
- **Gemini free tier for Agent 3 and the judge.** Structured-JSON output mode keeps the report parseable. Cost: zero.
- **Demo mode.** Visitors don't have a model file. Pre-computed results load instantly, work when the LLM quota is exhausted, and survive the free host's restarts.
- **Docker deployment.** PDF rendering needs native libraries (Pango) that a plain Python runtime lacks.

## Limitations

I'd rather you hear these from me:

**Evaluation**
- **Small and single-labeler.** 35 cases, all labeled by me. Confidence intervals are wide (shown above).
- **The judge is the same model family as the writer.** Gemini grades Gemini. Manual spot-check (`scripts/spot_check_judge.py`) agreed with the judge's verdict on 7/10 randomly sampled cases (which is a sanity check, not a validation).
- **Labels are per-row; reports are per-model.** The report describes the model's failures overall, while my labels describe individual failures; the score measures whether the report's main driver matches the driver of a specific error. A plausible explanation for the spread (Heart 100%, Loan 71% vs. Adult and Credit Default 0%) is that a model-level report fits models whose errors share one dominant driver better than models whose errors are spread across several; I have not tested this.
- **Only the first 20 cases informed the prompt.** The remaining 15 are held-out, but the sample is still small.

**Method**
- **Severity is a heuristic.** The tool sees only mispredicted rows, so "83% of failures fall in this range" is a *share of failures*, not that segment's *error rate*. Real per-segment error rates would need the correctly predicted rows too.
- **Counterfactuals are single-feature and grid-based** (5 step sizes, both directions). They find *a* small flip, not the globally smallest or a multi-feature one, and ignore whether the change is realistic or actionable (you can't lower someone's age). Feature ranges are estimated from the mispredicted rows only. The "brittle / moderate / robust" cut-offs (10% / 25% of range) are judgement calls. `avg_features_to_flip` is always 1 by construction.
- **SHAP attributes model behaviour; it does not prove causes.** LLM narratives can contain mistakes — the PDF footer says so.
- **SHAP is computed on at most 150 sampled failures** to bound time and memory.
- **Scope:** binary classifiers, tree ensembles (SHAP `TreeExplainer`), scikit-learn pickles. Categorical features are label-encoded.

**Engineering**
- **Pickle uploads can execute code**, so uploads are disabled on the public site. A real service would need sandboxing or a safe model format (ONNX / skops).
- **Free-tier hosting:** jobs live in memory (lost on restart), one analysis at a time, 512 MB RAM (large models can run out of memory), ~1 minute cold start, Gemini 15 requests/minute (a full eval takes ~15 minutes).

## Roadmap

- Accept the full test set to compute real per-segment error rates (and fix severity)
- Constraint-aware, multi-feature counterfactuals with immutable features
- Safe model formats; a persistent job store
- A second human labeler and a different-family judge model

## License

MIT
