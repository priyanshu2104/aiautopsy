### Agreement with human root-cause labels

| Group | Cases | Full match | Precision (95% CI) | Weighted score |
|---|---|---|---|---|
| **All** | 35 | 15 | **43%** (28%–59%) | 50% |
| Dev — 3 models (used to tune the prompt) | 20 | 11 | 55% (34%–74%) | 65% |
| Held-out — 5 models (labeled blind, never tuned on) | 15 | 4 | 27% (11%–52%) | 30% |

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
| 5.4 | 7.7 | 7.6 |

_2 case(s) errored and are counted as misses: fraud_03, adult_00_