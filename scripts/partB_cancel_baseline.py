import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, NUMERIC, build_features, build_pipeline, get_freq_counts
from src.eta_utils import md, write_section

REPORT = "reports/partB_cancel_risk.md"
from functools import partial
write_section = partial(write_section, path=REPORT)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
ytr, yte = train["cancelled"], test["cancelled"]
freq = get_freq_counts(train)

# ---------------- task 9: framing and imbalance ----------------
counts = pd.DataFrame({"set": ["train", "test"],
                       "not_cancelled": [int((ytr == 0).sum()), int((yte == 0).sum())],
                       "cancelled": [int(ytr.sum()), int(yte.sum())],
                       "positive_rate": [ytr.mean(), yte.mean()]})
dummy_acc = accuracy_score(yte, np.zeros(len(yte), dtype=int))      # "never cancelled"
noskill = float(yte.mean())
print(counts.to_string(index=False))
print(f"never-cancelled dummy accuracy: {dummy_acc:.4f} | no-skill PR-AUC (test positive rate): {noskill:.4f}")

# ---------------- task 10: leakage demonstration ----------------
LEAKY = ["refund_issued", "delivery_time_min"]


def add_leaky(df, freq_counts):
    X = build_features(df, freq_counts)
    for c in LEAKY:
        X[c] = df[c].to_numpy()
    return X


pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC + LEAKY),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)])
leaky = Pipeline([("features", FunctionTransformer(add_leaky, kw_args={"freq_counts": freq})),
                  ("prep", pre), ("model", LogisticRegression(max_iter=1000))]).fit(train, ytr)
leaky_auc = roc_auc_score(yte, leaky.predict_proba(test)[:, 1])
print(f"LEAKY logistic regression (with refund_issued and delivery_time_min) test ROC-AUC: {leaky_auc:.4f}")

# ---------------- task 11: logistic regression on the leak-free features ----------------


def metrics(y, pred, proba):
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, proba),
            "roc_auc": roc_auc_score(y, proba)}


def hand(cm):
    tn, fp, fn, tp = cm.ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


out = {}
for label, kw in [("default", {}), ("class_weight=balanced", {"class_weight": "balanced"})]:
    pipe = build_pipeline(LogisticRegression(max_iter=1000, **kw), freq, linear=True).fit(train, ytr)
    proba = pipe.predict_proba(test)[:, 1]
    pred = pipe.predict(test)
    cm = confusion_matrix(yte, pred)
    m = metrics(yte, pred, proba)
    p, r, f = hand(cm)
    assert abs(p - m["precision"]) < 1e-12 and abs(r - m["recall"]) < 1e-12 and abs(f - m["f1"]) < 1e-12
    print(f"\n{label}: confusion matrix [[TN FP],[FN TP]] = {cm.tolist()}")
    print({k: round(v, 4) for k, v in m.items()}, "| hand-computed precision/recall/F1 match the library")
    out[label] = (cm, m, proba, pred)

cm0, m0, proba0, pred0 = out["default"]
order = np.argsort(-proba0)
top = list(order[:2]) + [i for i in order if yte.to_numpy()[i] == 1 and proba0[i] < 0.5][:3]
five = pd.DataFrame({"order_id": test["order_id"].to_numpy()[top],
                     "predicted_probability": proba0[top],
                     "class_prediction_at_0.5": pred0[top],
                     "actual": yte.to_numpy()[top]})
print("\ntwo highest-risk orders and three missed cancellations(default model):")
print(five.to_string(index=False))

# ---------------- write to the report ----------------
cm_md = lambda cm: md(pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["predicted 0", "predicted 1"]).reset_index())
rows = pd.DataFrame([{"model": k, **v[1]} for k, v in out.items()])
write_section("diagnostics", "# Part B Stage 2: cancellation-risk classifier\n\n"
              "Business costs: a missed cancellation costs INR 120, a needless confirmation call costs INR 15. "
              "Positive class = cancelled (1).\n\n## Class counts and baselines\n\n" + md(counts) +
              f"\n\n- Accuracy of the 'never cancelled' dummy on the test set: {dummy_acc:.4f}\n"
              f"- PR-AUC of a no-skill classifier (equals the test positive rate): {noskill:.4f}\n")
write_section("leakage", "## Leakage demonstration\n\n"
              "A plain logistic regression trained with refund_issued and delivery_time_min added to the "
              f"features reaches a test ROC-AUC of {leaky_auc:.4f} (a reporting figure only). "
              "Both columns are removed from everything that follows.\n\n"
              "### Leakage register additions (Stage 2)\n\n"
              "| Column | Used? | Reason |\n|---|---|---|\n"
              "| refund_issued | no | recorded after the order outcome; every cancelled order gets a refund |\n"
              "| delivery_time_min | no | only known after delivery, so unavailable at order time |\n"
              "| cancelled | no | it is the target |\n"
              "| order_id, customer_id | no | identifiers |\n"
              "| prep_time_min | no | actual kitchen time, known only after cooking (same decision as Stage 1); avg_prep_min is used |\n"
              "| rider_load | yes | known when the order is placed (same decision as Stage 1) |\n")
write_section("logistic", "## Logistic regression (leak-free features, threshold 0.5)\n\n"
              "Confusion matrices are on the test set.\n\n### Default\n\n" + cm_md(out["default"][0]) +
              "\n\n### Class weights (balanced)\n\n" + cm_md(out["class_weight=balanced"][0]) +
              "\n\n### Metrics\n\n" + md(rows) +
              "\n\nPrecision, recall and F1 were also computed by hand from the confusion-matrix cells and "
              "match the library values.\n\n### Class prediction vs predicted probability (five test orders, default model)\n\n"
              + md(five) + "\n") 