from functools import partial

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.eta_utils import md, write_section
from src.features import build_pipeline, get_freq_counts

write_section = partial(write_section, path="reports/partB_cancel_risk.md")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
ytr = train["cancelled"]
freq = get_freq_counts(train)
spw = float((ytr == 0).sum() / (ytr == 1).sum())

# same XGBoost settings as approach (e) in the five-approach comparison
xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1)
pipe = build_pipeline(xgb, freq, linear=False).fit(train, ytr)
pre, model = pipe[:-1], pipe["model"]
Xte = np.asarray(pre.transform(test), dtype=float)
names = list(pre["prep"].get_feature_names_out())

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xte)
if isinstance(sv, list):
    sv = sv[1]
sv = np.asarray(sv)
base = float(np.ravel(explainer.expected_value)[0])
margin = model.predict(Xte, output_margin=True)          # raw log-odds output
proba = model.predict_proba(Xte)[:, 1]

# global importance: mean absolute SHAP value
glob = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False).head(5)
glob_df = pd.DataFrame({"rank": range(1, 6), "feature": glob.index, "mean_abs_shap": glob.values})
print(glob_df.to_string(index=False))

# three test orders: highest risk, near the median, lowest risk
cases = [("highest predicted risk", int(np.argmax(proba))),
         ("near the median", int(np.argmin(np.abs(proba - np.median(proba))))),
         ("lowest predicted risk", int(np.argmin(proba)))]
summary, contrib = [], []
for label, i in cases:
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"additivity failed for {label}: {total} vs {margin[i]}"
    print(f"{label}: order {test['order_id'].iloc[i]}  p={proba[i]:.4f}  base={base:.4f}  "
          f"sum SHAP={sv[i].sum():.4f}  base+sum={total:.5f}  raw margin={margin[i]:.5f}  -> additivity OK")
    summary.append({"case": label, "order_id": int(test["order_id"].iloc[i]), "predicted_probability": proba[i],
                    "actual_cancelled": int(test["cancelled"].iloc[i]), "base_value": base,
                    "sum_of_shap": sv[i].sum(), "base_plus_sum": total, "raw_margin": float(margin[i])})
    for j in np.argsort(-np.abs(sv[i]))[:3]:
        contrib.append({"case": label, "feature": names[j], "shap_value": sv[i][j],
                        "direction": "raises risk (+)" if sv[i][j] > 0 else "lowers risk (-)"})
summ_df, con_df = pd.DataFrame(summary), pd.DataFrame(contrib)
print(con_df.to_string(index=False))

write_section("shap", "## SHAP explanations (XGBoost, tree explainer)\n\n"
              "XGBoost with scale_pos_weight was fitted on the training set for this task only (the logistic "
              "regression is the model that is saved and served). SHAP values are in log-odds units on the raw "
              "model output; positive values push towards cancellation.\n\n### Global importance: five features with the "
              "highest mean absolute SHAP value (test set)\n\n" + md(glob_df) +
              "\n\n### Three test orders\n\nBase value + sum of the SHAP values equals the raw margin "
              "(predict with output_margin=True) within 1e-4; this was asserted for all three orders.\n\n" + md(summ_df) +
              "\n\nTop three feature contributions per order:\n\n" + md(con_df) + "\n")