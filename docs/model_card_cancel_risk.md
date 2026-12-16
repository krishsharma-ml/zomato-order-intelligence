# Model card: cancellation-risk model

## Intended use
Flag orders that are likely to be cancelled so the operations team can confirm them proactively. Decision support only: a flag
leads to a confirmation message or call, never to refusing or penalising a customer.

## Model
Logistic regression (default settings) in a pipeline whose first step is build_features. File: models/cancel_pipeline.joblib.
Threshold 0.11 (models/cancel_threshold.json), chosen on out-of-fold training predictions to minimise expected cost
(missed cancellation INR 120, needless call INR 15). A neural network and an XGBoost model were tried and not chosen.

## Training data
9,568 synthetic training orders; 626 cancelled (6.5%). Leakage columns refund_issued and delivery_time_min are excluded because they are not known at order time.

## Metrics (test set, 2,392 orders, 157 cancellations)
- PR-AUC 0.3358 (no-skill 0.0656); ROC-AUC 0.8039
- At threshold 0.11: recall 0.554, precision 0.225; TN 1935, FP 300, FN 70, TP 87
- Expected cost INR 5393 per 1,000 orders (INR 7,218 at the 0.5 threshold; INR 7,876 if no order is flagged)

### By segment (city)

| city | orders | cancellations | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1660 | 0.5152 | 0.1423 | 0.1977 |
| Delhi | 450 | 25 | 0.1356 | 0.4800 | 0.1153 | 0.1967 |
| Hyderabad | 426 | 29 | 0.1502 | 0.6552 | 0.1134 | 0.2969 |
| Mumbai | 525 | 29 | 0.2057 | 0.6207 | 0.1815 | 0.1667 |
| Pune | 473 | 41 | 0.1438 | 0.5122 | 0.1088 | 0.3088 |

## Limitations
Only about 30 real cancellations per city in the test set, so the per-city figures are noisy. The model misses about 45% of cancellations at this threshold.
Probabilities come from synthetic data; real behaviour may differ. Needs retraining if PSI of a model feature exceeds 0.2 twice in a row.

## Ethical considerations
The model uses city and payment mode. Selection rates by city are in the fairness section of the Part E report. A flag must not lead to worse
service for the customer. Cash-on-delivery customers are flagged more often, so the confirmation should be friendly and optional.
No identifiers are stored in prediction logs.
