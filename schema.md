# AI Autopsy — Data Schemas

## Agent 1 → Agent 2: InvestigatorOutput

```json
{
  "agent": "investigator",
  "version": "1.0",
  "model": "Telco Customer Churn Predictor",
  "total_failures": 310,
  "top_features": [
    {"feature": "Contract", "mean_abs_shap": 0.0816}
  ],
  "failure_patterns": [
    {
      "feature": "Contract",
      "range": "(-0.002, 0.4]",
      "failure_count": 259,
      "failure_rate": 0.835
    }
  ]
}
```

## Agent 2 → Agent 3: CounterfactualOutput

```json
{
  "agent": "counterfactual",
  "version": "1.0",
  "method": "manual_perturbation",
  "attempted": 10,
  "found": 6,
  "success_rate": 0.6,
  "avg_features_to_flip": 1.0,
  "median_pct_change": 14.2,
  "brittleness": "moderate",
  "examples": [
    {
      "features_changed": ["MonthlyCharges"],
      "delta": {"MonthlyCharges": -9.435},
      "original_value": {"MonthlyCharges": 78.55},
      "counterfactual_value": {"MonthlyCharges": 69.115},
      "pct_change": 10.0,
      "prediction_flipped": true,
      "row_id": 0
    }
  ]
}
```

*Note: `avg_features_to_flip` is always `1.0` (single-feature search) and kept only for compatibility; use `median_pct_change` and `brittleness` instead.*

## Agent 3 → Frontend/PDF: ReportOutput → Real example

```json
{
  "severity": "HIGH",
  "executive_summary": "The Telco Customer Churn Predictor exhibits an 83.5% failure rate concentrated in specific Contract ranges, driven heavily by short tenure values. Model misclassifications stem from improper weighting of Contract alongside tenure and OnlineSecurity.",
  "root_cause": "The primary feature Contract along with secondary features tenure and OnlineSecurity drive misclassifications by mishandling intermediate contract types and shorter durations. Favorable or moderate Contract values pull predictions toward non-churn and miss true churners, while severe MonthlyCharges and low tenure values push false positives or fail to override the primary score.",
  "failure_patterns": [
    "Pattern 1: Contract in (-0.002, 0.4]: 259 failures (83.5%)",
    "Pattern 2: tenure in (0.932, 14.6]: 152 failures (49.0%)"
  ],
  "counterfactual_insight": "On average, adjusting 1.0 features such as MonthlyCharges or tenure successfully flips the model prediction with a 60% success rate.",
  "recommendations": [
    "Retrain the model with explicit interaction terms between Contract and tenure to better capture churn risk for customers with tenure < 14.6 months.",
    "Adjust decision thresholds for customers where Contract is in (-0.002, 0.4] and MonthlyCharges exceeds $75.00.",
    "Collect an additional 300+ samples for customers with OnlineSecurity disabled and tenure between 0.932 and 14.6 months to correct the 49.0% failure rate."
  ],
  "confidence": 0.85,
  "agent": "reporter",
  "version": "1.0",
  "model_name": "Telco Customer Churn Predictor",
  "llm_model": "gemini-flash-lite-latest"
}
```
