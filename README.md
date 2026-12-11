# Zomato Order Intelligence Platform (capstone)

Synthetic food-delivery data (seed 2026). Parts A to E build a cleaned dataset, ETA
and cancellation models, segmentation, a support assistant and an API.
Stack used: Python 3.12 on Windows.

## Data dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in rupees, some rows stored as text such as INR 1,240 |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

### Other files

- restaurants.csv: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- customers.csv: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (used in Part C).
- interactions.csv: user_id, restaurant_id, rating (1 to 5); a separate rating panel, user_id is not customers.csv's customer_id.
- tickets.csv: ticket_id, text, category (six support categories).
- help_center.json: 18 policy documents (doc_id, text).
- golden_set.json: 16 questions with the expected_doc_id that answers each.
- anomaly_truth.csv: order_id of the 120 orders with an injected abnormal basket (only for scoring Part C).
- train.csv, test.csv: cleaned orders split 80/20 (seed 42, stratified on cancelled) with the is_value_outlier flag; missing values kept.
- train_imputed.csv, test_imputed.csv: the same split with missing values filled using training medians/mode.

## Reproduce

Run every script from the repository root, in this order:

1. `python data/generate_data.py` prints the dataset self-report (12,400 raw order rows).
2. `$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py` prints cleaned rows: 11960.
3. `$env:PYTHONPATH="."; python scripts/partA_audit_stats.py` writes the Part A statistics report.
4. `python scripts/partB_eta_setup.py` prints baseline test RMSE 14.7496 and design matrix rank 32 of 32.
5. `python scripts/partB_eta_models.py` prints linear CV RMSE 5.4241 and best k = 15.
6. `python scripts/partB_eta_regularised.py` prints Ridge/Lasso/ElasticNet CV RMSE about 5.42; Lasso zeroes 11 of 31 coefficients.
7. `python scripts/partB_eta_trees.py` prints random forest OOB R2 0.8378 and XGBoost best iteration 179.
8. `python scripts/partB_eta_tuning.py` prints tuned XGBoost CV RMSE 5.5216.
9. `python scripts/partB_eta_final.py` prints FINAL test RMSE 5.5786 (62.2% below baseline) and saves models/eta_pipeline.joblib.
10. `python scripts/partB_cancel_baseline.py` prints dummy accuracy 0.9344 and leaky ROC-AUC 0.9977.
11. `python scripts/partB_cancel_compare.py` prints best approach: default logistic regression, PR-AUC 0.2650 (near-tie).
12. `python scripts/partB_cancel_tree.py` prints unpruned train/test PR-AUC 1.000/0.085, pruned 0.2145/0.2150, root Gini 0.122292.
13. `python scripts/partB_cancel_threshold.py` prints threshold 0.11 and test cost 5393 vs 7218 at 0.5.
14. `python scripts/partB_cancel_shap.py` prints additivity OK for three orders.
15. `python scripts/partB_neural.py` prints 4353 parameters, early stop at epoch 19, MLP cost 5569 vs 5393.

