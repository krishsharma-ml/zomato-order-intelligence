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

Python 3.12 on Windows. Install once:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run every command from the repository root. Set the path once per terminal: `$env:PYTHONPATH="."` (PowerShell) or `export PYTHONPATH=.` (macOS/Linux). Each line gives the result the script prints.

| # | Command | Result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | 12,400 raw order rows, 400 duplicates, cancel rate 0.0653 |
| 2 | `python scripts/partA_clean_and_audit.py` | cleaned rows 11960; outliers train 124, test 30 |
| 3 | `python scripts/partA_audit_stats.py` | merge OK, NumPy and pandas agree, report written |
| 4 | `python scripts/partB_eta_setup.py` | baseline RMSE 14.7496, design matrix rank 32 of 32 |
| 5 | `python scripts/partB_eta_models.py` | linear CV RMSE 5.4241, best k = 15 |
| 6 | `python scripts/partB_eta_regularised.py` | Lasso CV RMSE 5.4194, 11 of 31 coefficients zero |
| 7 | `python scripts/partB_eta_trees.py` | random forest OOB R2 0.8378, XGBoost best iteration 179 |
| 8 | `python scripts/partB_eta_tuning.py` | tuned XGBoost CV RMSE 5.5216 |
| 9 | `python scripts/partB_eta_final.py` | FINAL test RMSE 5.5786, 62.2% below baseline, model saved |
| 10 | `python scripts/partB_cancel_baseline.py` | dummy accuracy 0.9344, leaky ROC-AUC 0.9977 |
| 11 | `python scripts/partB_cancel_compare.py` | best by PR-AUC: default logistic regression 0.2650 (near-tie) |
| 12 | `python scripts/partB_cancel_tree.py` | unpruned test PR-AUC 0.085, pruned 0.215, root Gini 0.122292 |
| 13 | `python scripts/partB_cancel_threshold.py` | threshold 0.11; test cost 5,393 vs 7,218 INR per 1,000 orders |
| 14 | `python scripts/partB_cancel_shap.py` | SHAP additivity OK for three orders |
| 15 | `python scripts/partB_neural.py` | 4,353 parameters, early stop at epoch 19, MLP cost 5,569 |
| 16 | `python scripts/partC_segments.py` | chosen K = 3; PCA ratios sum to 1; 3 components for 95% |
| 17 | `python scripts/partC_anomaly.py` | z-score F1 1.000, IQR 0.870, isolation forest 0.975 |
| 18 | `python scripts/partC_recommender.py` | RMSE global mean 1.1751, item-based 1.0055 |
| 19 | `python scripts/partD_build_index.py` | 18 documents, 384 dimensions, collection count 18 |
| 20 | `python scripts/partD_retrieval_eval.py` | Hit Rate at 3: hybrid 0.875; best MRR 0.863 (with cross-encoder) |
| 21 | `python scripts/partD_threshold.py` | chosen similarity threshold 0.25 (combined rate 0.833) |
| 22 | `python scripts/partD_triage.py` | accuracy zero-shot 0.71, few-shot 0.84 |
| 23 | `python scripts/partD_guardrails.py` | injection recall 0.60 / 0.50 / combined 0.80; output guard masks data |
| 24 | `python scripts/partD_evaluate.py` | mean judge accuracy 4.06; writes data/human_grades.json |
| 25 | `python scripts/partD_human_vs_judge.py` | mean absolute difference 1.625, share within one point 0.625 |
| 26 | `python tests/api_checks.py` | ALL API CHECKS PASSED |
| 27 | `python scripts/partE_latency.py` | P50 11.18 ms, P95 19.51 ms, P99 21.77 ms |
| 28 | `python mlops/pipeline_gates.py` | ALL GATES PASSED (exit status 0) |
| 29 | `python mlops/drift.py` | no drift train vs test; distance_km PSI 4.89 on the shifted copy |
| 30 | `python scripts/partE_responsible.py` | selection ratio 0.659 (flagged); 38 privacy rows; model cards written |

Notes: step 19 must run before steps 20 to 24 and 26 (the Chroma store is not committed). Steps 21 to 25 need the local language model and download about 1 GB the first time. Re-running the Part A scripts rewrites reports/partA_data_audit.md, so the analysis section at the bottom of that file must be kept. Steps 24 and 25 use data/human_grades.json, which holds my own grades; the evaluate script does not overwrite it.

## Free-path choices

- **Language model:** Qwen2.5-0.5B-Instruct through Hugging Face transformers, on CPU (no stub was used). It is used for ticket triage, answer generation, the second-level injection check and the judge.
- **Embeddings:** sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, normalised); re-ranker cross-encoder/ms-marco-MiniLM-L-6-v2; vector store ChromaDB with cosine distance.
- **Docker:** not available on this machine, so the image was not built; the Dockerfile is committed and the API was run locally (see docs/verification_log.md, section 4).
- **Stack:** Python 3.12 on Windows; versions pinned in requirements.txt (the CPU build of PyTorch is installed through the extra index on its first line).

## Run the API

```
$env:PYTHONPATH="."
python scripts/partD_build_index.py
uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000/docs to try the endpoints. With Docker: `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api` (the container has no Chroma store, so /support/ask returns the refusal text).

## Repository layout

`data/` generator and datasets; `src/` cleaning, features, retrieval and model code; `scripts/` one runnable script per stage; `reports/` the Markdown reports; `experiments/` experiment log; `models/` saved models and thresholds; `prompts/` the prompt files; `app/` FastAPI service; `guardrails/` input and output guards; `mlops/` gates, monitoring and drift; `tests/` API checks; `docs/` verification log, model cards and decisions.
