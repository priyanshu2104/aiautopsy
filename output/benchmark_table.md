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
