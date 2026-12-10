import hashlib
import json
import os
from functools import partial

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.cancel_models import make_cancel_pipeline
from src.eta_utils import md, write_section
from src.features import get_freq_counts

write_section = partial(write_section, path="reports/partB_cancel_risk.md")
FN_COST, FP_COST = 120, 15

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
ytr, yte = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
freq = get_freq_counts(train)

choice = json.load(open("experiments/cancel_choice.json"))["best_approach"]
print("model chosen in the five-approach comparison:", choice)
pipe = make_cancel_pipeline(choice, freq, train["cancelled"])


def evaluate(y, proba, t):
    pred = proba >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = (FN_COST * fn + FP_COST * fp) / len(y) * 1000
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(cost=cost, recall=rec, precision=prec, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# threshold chosen on OUT-OF-FOLD training predictions only
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(pipe, train, train["cancelled"], cv=folds, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = np.array([evaluate(ytr, oof, t)["cost"] for t in grid])
best_t = float(grid[int(np.argmin(costs))])        # argmin returns the lowest threshold on ties
print(f"best threshold on out-of-fold training predictions: {best_t} "
      f"(cost {costs.min():.0f} INR per 1,000 orders; at 0.5: {evaluate(ytr, oof, 0.5)['cost']:.0f})")

# fit on the whole training set, then touch the test set once
pipe.fit(train, train["cancelled"])
proba_te = pipe.predict_proba(test)[:, 1]
at_best, at_half = evaluate(yte, proba_te, best_t), evaluate(yte, proba_te, 0.5)
flag_none = FN_COST * yte.sum() / len(yte) * 1000
flag_all = FP_COST * (yte == 0).sum() / len(yte) * 1000
print("test @ chosen threshold:", {k: round(v, 3) for k, v in at_best.items()})
print("test @ 0.5             :", {k: round(v, 3) for k, v in at_half.items()})
print(f"test cost if we flag nothing: {flag_none:.0f}; flag everything: {flag_all:.0f}")

os.makedirs("models", exist_ok=True)
json.dump({"threshold": best_t, "chosen_approach": choice, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
           "oof_cost_per_1000_at_threshold": round(float(costs.min()), 2)},
          open("models/cancel_threshold.json", "w"), indent=1)

path = "models/cancel_pipeline.joblib"
joblib.dump(pipe, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert size_mb < 25
back = joblib.load(path)
assert np.allclose(back.predict_proba(test.head(5))[:, 1], pipe.predict_proba(test.head(5))[:, 1])
print(f"saved {path}: {size_mb:.2f} MB, SHA-256 {sha}; reload check OK; test PR-AUC {average_precision_score(yte, proba_te):.4f}")

sweep = pd.DataFrame({"threshold": grid, "oof_cost_inr_per_1000": costs})
shown = sweep[(np.round(sweep["threshold"] * 100) % 5 == 0) | (sweep["threshold"] == best_t)]
cmp = pd.DataFrame([{"threshold": best_t, **at_best}, {"threshold": 0.5, **at_half}])
cmp = cmp.rename(columns={"cost": "cost_inr_per_1000"})
write_section("threshold", "## Threshold chosen by business cost\n\n"
              f"Model: {choice}. Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1000. "
              "Thresholds 0.05 to 0.95 in steps of 0.01 were swept on out-of-fold training predictions (5 stratified folds). "
              f"Chosen threshold: **{best_t}** (saved in models/cancel_threshold.json). Every fifth value of the sweep:\n\n"
              + md(shown) + "\n\nTest set, evaluated once with the fixed threshold:\n\n" + md(cmp) +
              f"\n\nFor comparison, flagging no order costs {flag_none:.0f} and flagging every order costs {flag_all:.0f} "
              f"INR per 1,000 test orders.\n\nSaved pipeline: `{path}`, {size_mb:.2f} MB, SHA-256 `{sha}`.\n")