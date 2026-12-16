import json
from functools import partial

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.eta_utils import md, write_section
from src.features import CATEGORICAL, NUMERIC

write_section = partial(write_section, path="reports/partE_serving_and_responsible_ai.md")
FN_COST, FP_COST = 120, 15

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
y = test["cancelled"].to_numpy()
proba = cancel.predict_proba(test)[:, 1]
flag = (proba >= thr).astype(int)

# ---------------- (i) fairness by city ----------------
rows = []
for c in sorted(test["city"].unique()):
    m = (test["city"] == c).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y[m], flag[m], labels=[0, 1]).ravel()
    rows.append({"city": c, "orders": int(m.sum()), "cancellations": int(y[m].sum()),
                 "selection_rate": float(flag[m].mean()), "true_positive_rate": tp / (tp + fn) if tp + fn else np.nan,
                 "false_positive_rate": fp / (fp + tn), "precision": tp / (tp + fp) if tp + fp else np.nan})
fair = pd.DataFrame(rows)
dpd = fair["selection_rate"].max() - fair["selection_rate"].min()
eod = fair["true_positive_rate"].max() - fair["true_positive_rate"].min()
ratio = fair["selection_rate"].min() / fair["selection_rate"].max()
print(fair.round(3).to_string(index=False))
print(f"demographic parity difference {dpd:.3f} | equal-opportunity difference {eod:.3f} | selection ratio {ratio:.3f} "
      f"({'FLAGGED (below 0.80)' if ratio < 0.8 else 'not flagged'})")
write_section("fairness", "## Fairness check by city\n\n"
              f"At the chosen cancel-risk threshold ({thr}) on the test set. Selection rate = share of orders flagged; "
              "true-positive rate = share of real cancellations caught; false-positive rate = share of completed orders flagged.\n\n"
              + md(fair) + f"\n\n- Demographic parity difference (max - min selection rate): {dpd:.4f}\n"
              f"- Equal-opportunity difference (max - min true-positive rate): {eod:.4f}\n"
              f"- Selection ratio (lowest / highest selection rate): {ratio:.4f} (below 0.80 is flagged: {'YES' if ratio < 0.8 else 'no'})\n")

# ---------------- (ii) privacy: every column of every generated data file ----------------
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
P = {
 "restaurants.csv": {"restaurant_id": (D, "pseudonymise before sharing", "names one business and links to its orders"),
                     "cuisine": (N, "keep", "describes the restaurant, not a person"),
                     "rating": (N, "keep", "aggregate quality score"), "avg_prep_min": (N, "keep", "business statistic"),
                     "price_tier": (N, "keep", "business statistic")},
 "customers.csv": {"customer_id": (D, "pseudonymise; never log", "one id per person"),
                   "city": (Q, "keep as a coarse field", "with other fields it narrows down a person"),
                   "monthly_orders": (Q, "keep, generalise when shared", "behaviour pattern can single out a person"),
                   "avg_order_value_inr": (Q, "keep, generalise when shared", "behaviour pattern"),
                   "promo_share": (Q, "keep, generalise when shared", "behaviour pattern"),
                   "late_night_share": (Q, "keep, generalise when shared", "behaviour pattern")},
 "orders.csv": {"order_id": (D, "never log", "points to one transaction"),
                "customer_id": (D, "pseudonymise; never log", "one id per person"),
                "restaurant_id": (D, "pseudonymise before sharing", "names one business"),
                "order_ts": (Q, "keep, round to the hour when shared", "exact time plus place can single out an order"),
                "city": (Q, "keep as a coarse field", "location proxy"),
                "items": (N, "keep", "order size"), "order_value_inr": (N, "keep", "amount only"),
                "distance_km": (Q, "keep, bucket when shared", "proxy for where the customer lives"),
                "prep_time_min": (N, "keep", "kitchen statistic"), "rider_load": (N, "keep", "operations statistic"),
                "weather": (N, "keep", "public information"), "payment_mode": (N, "keep", "category only, no account data"),
                "promo_used": (N, "keep", "flag"), "delivery_time_min": (N, "keep", "outcome"),
                "cancelled": (N, "keep", "outcome"), "refund_issued": (N, "keep", "outcome")},
 "anomaly_truth.csv": {"order_id": (D, "keep only for evaluation", "points to one transaction")},
 "interactions.csv": {"user_id": (D, "pseudonymise before sharing", "one id per rater"),
                      "restaurant_id": (D, "pseudonymise before sharing", "names one business"),
                      "rating": (N, "keep", "score only")},
 "tickets.csv": {"ticket_id": (D, "never log", "points to one complaint"),
                 "text": (Q, "mask personal data before storing", "free text can contain names, phone numbers, addresses"),
                 "category": (N, "keep", "label")},
 "help_center.json": {"doc_id": (N, "keep", "policy identifier"), "text": (N, "keep", "public policy text")},
 "golden_set.json": {"question": (N, "keep", "synthetic test question"), "expected_doc_id": (N, "keep", "label")},
}
for f, cols in P.items():                                    # the table must cover every real column / key
    real = (set(pd.read_csv(f"data/{f}", nrows=0).columns) if f.endswith(".csv")
            else set(json.load(open(f"data/{f}", encoding="utf-8"))[0].keys()))
    assert real == set(cols), (f, real ^ set(cols))
priv = pd.DataFrame([{"file": f, "column_or_key": c, "class": v[0], "decision": v[1], "reason": v[2]}
                     for f, cols in P.items() for c, v in cols.items()])
print("privacy table rows:", len(priv), "| every column of every file covered")
write_section("privacy", "## Privacy classification of every column and key\n\n" + md(priv) +
              "\n\nPseudonymisation replaces an identifier with a code (for example a salted hash) so that the person can only be "
              "re-identified with a separately kept key. Anonymisation removes or generalises the data irreversibly so that nobody can be "
              "re-identified, even with extra information.\n\n"
              "Decision for prediction logs: they store **no identifiers at all** (no customer_id, order_id or raw request), only the timestamp, "
              "model version, endpoint, prediction, confidence and latency. The logs are used to monitor the service, which does not "
              "need to know who the customer is, and data that is never stored cannot leak.\n")

# ---------------- (iv) human oversight bands from the Stage 2 cost sweep ----------------
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(cancel, train, train["cancelled"], cv=folds, method="predict_proba")[:, 1]
ytr = train["cancelled"].to_numpy()
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
t_high = next((float(t) for t in grid if t > thr and (oof >= t).sum() > 0 and ytr[oof >= t].mean() >= 0.5), 0.5)
print(f"band edges: {thr} (cost-optimal threshold) and {t_high} (first out-of-fold threshold where at least half of the flagged orders cancel)")
bands = [("low risk", proba < thr, f"below {thr}", "no action"),
         ("medium risk", (proba >= thr) & (proba < t_high), f"{thr} to below {t_high}", "proactive confirmation message"),
         ("high risk", proba >= t_high, f"{t_high} and above", "human support call")]
orows = []
for name, m, rng_, action in bands:
    n, c = int(m.sum()), int(y[m].sum())
    orows.append({"band": name, "probability_range": rng_, "action": action,
                  "orders_per_1000": 1000 * n / len(y), "cancel_rate_in_band": c / n if n else 0.0,
                  "cancellations_per_1000": 1000 * c / len(y),
                  "action_cost_inr_per_1000": 0.0 if name == "low risk" else 1000 * n / len(y) * FP_COST,
                  "cancellation_loss_inr_per_1000": 1000 * c / len(y) * FN_COST})
over = pd.DataFrame(orows)
print(over.round(2).to_string(index=False))
write_section("oversight", "## Human-oversight policy\n\n"
              f"The lower band edge is the cost-optimal threshold {thr} from the Stage 2 sweep (flagging pays off above 15 / (120 + 15)). "
              f"The upper edge {t_high} is the first threshold on the out-of-fold sweep at which at least half of the flagged orders really cancel, "
              "so a person's time is spent where a call is most likely to prevent a cancellation. Volumes are measured on the test set. "
              "Action cost uses the INR 15 confirmation cost from the brief for every flagged order; the extra cost of a human call is not "
              "given in the brief and is not included. Loss = cancellations x INR 120 if nothing is done (an upper bound on what an action can save).\n\n"
              + md(over) + "\n")

# ---------------- (iii) model cards ----------------
yt, pe = test["delivery_time_min"].to_numpy(), eta.predict(test)
rm = lambda m: float(np.sqrt(np.mean((yt[m] - pe[m]) ** 2)))
base = float(np.sqrt(np.mean((yt - train["delivery_time_min"].mean()) ** 2)))
cityseg = pd.DataFrame([{"segment": f"city: {c}", "orders": int((test.city == c).sum()), "rmse": rm((test.city == c).to_numpy())}
                        for c in sorted(test.city.unique())])
band = pd.cut(test["distance_km"], [0, 3, 6, np.inf], labels=["short (<=3 km)", "medium (3-6 km)", "long (>6 km)"])
bandseg = pd.DataFrame([{"segment": f"distance: {b}", "orders": int((band == b).sum()), "rmse": rm((band == b).to_numpy())}
                        for b in band.cat.categories] +
                       [{"segment": "distance missing", "orders": int(test.distance_km.isna().sum()), "rmse": rm(test.distance_km.isna().to_numpy())}])
seg = pd.concat([cityseg, bandseg], ignore_index=True)
overall_rmse = rm(np.ones(len(yt), dtype=bool))
open("docs/model_card_eta.md", "w", encoding="utf-8").write(f"""# Model card: delivery-time (ETA) model

## Intended use
Show a customer an estimated delivery time when an order is placed. For use inside the order-intelligence service only; not for
rider pay, penalties or any decision about a person. Longer trips should be shown as a time range.

## Model
Lasso regression (alpha 0.01) in a scikit-learn pipeline whose first step is build_features. File: models/eta_pipeline.joblib.
Chosen by lowest 5-fold cross-validated RMSE among 23 logged runs (experiments/experiment_log.csv). Never load the file from an untrusted source.

## Training data
9,568 training orders (80% of the cleaned orders) from a synthetic generator (seed 2026); no real customers or real Zomato data.
Features: {', '.join(NUMERIC + CATEGORICAL)}. prep_time_min is excluded because it is only known after cooking; rider_load is used.

## Metrics (test set, 2,392 orders)
- Test RMSE {overall_rmse:.3f} minutes (baseline: predicting the training mean gives {base:.3f}; {100 * (1 - overall_rmse / base):.1f}% better)
- Test MAE {mean_absolute_error(yt, pe):.3f} minutes; R2 {r2_score(yt, pe):.3f}

### By segment (RMSE in minutes)

{md(seg)}

## Limitations
Least reliable when distance_km is missing (the median is substituted and distance is the strongest feature). The error grows with distance.
Trained on synthetic data covering four months in five cities; real traffic, festivals or new cities could behave differently.
Weather is taken as given and is not forecast.

## Ethical considerations
The model uses city but no personal attributes of the customer. Errors are similar across cities (see the table), but Pune is the highest.
A wrong estimate can disappoint a customer, so shown times should include a range. No identifiers are stored with predictions.
""")

cm = confusion_matrix(y, flag, labels=[0, 1]).ravel()
cost = (FN_COST * cm[2] + FP_COST * cm[1]) / len(y) * 1000
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(f"""# Model card: cancellation-risk model

## Intended use
Flag orders that are likely to be cancelled so the operations team can confirm them proactively. Decision support only: a flag
leads to a confirmation message or call, never to refusing or penalising a customer.

## Model
Logistic regression (default settings) in a pipeline whose first step is build_features. File: models/cancel_pipeline.joblib.
Threshold {thr} (models/cancel_threshold.json), chosen on out-of-fold training predictions to minimise expected cost
(missed cancellation INR {FN_COST}, needless call INR {FP_COST}). A neural network and an XGBoost model were tried and not chosen.

## Training data
9,568 synthetic training orders; 626 cancelled (6.5%). Leakage columns refund_issued and delivery_time_min are excluded because they are not known at order time.

## Metrics (test set, 2,392 orders, 157 cancellations)
- PR-AUC {average_precision_score(y, proba):.4f} (no-skill {y.mean():.4f}); ROC-AUC {roc_auc_score(y, proba):.4f}
- At threshold {thr}: recall {cm[3] / (cm[3] + cm[2]):.3f}, precision {cm[3] / (cm[3] + cm[1]):.3f}; TN {cm[0]}, FP {cm[1]}, FN {cm[2]}, TP {cm[3]}
- Expected cost INR {cost:.0f} per 1,000 orders (INR 7,218 at the 0.5 threshold; INR 7,876 if no order is flagged)

### By segment (city)

{md(fair)}

## Limitations
Only about 30 real cancellations per city in the test set, so the per-city figures are noisy. The model misses about 45% of cancellations at this threshold.
Probabilities come from synthetic data; real behaviour may differ. Needs retraining if PSI of a model feature exceeds 0.2 twice in a row.

## Ethical considerations
The model uses city and payment mode. Selection rates by city are in the fairness section of the Part E report. A flag must not lead to worse
service for the customer. Cash-on-delivery customers are flagged more often, so the confirmation should be friendly and optional.
No identifiers are stored in prediction logs.
""")
print("wrote docs/model_card_eta.md and docs/model_card_cancel_risk.md")