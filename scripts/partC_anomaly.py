from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partC_customer_intelligence.md")
FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
X = orders[FEATS].copy()
X = X.fillna(X.median())                                   # median imputation of missing numeric values
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
present = truth & set(orders["order_id"])
print(f"orders: {len(orders)} | injected anomalies in the file: {len(truth)} | still present after cleaning: {len(present)}")


def score(name, flag):
    ids = set(orders["order_id"][flag])
    tp = len(ids & present)
    prec = tp / len(ids) if ids else 0.0
    rec = tp / len(present)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"method": name, "flagged": len(ids), "true_positives": tp,
            "precision": prec, "recall": rec, "f1": f1}


v = X["order_value_inr"]
z = np.abs(stats.zscore(v))
q1, q3 = v.quantile([0.25, 0.75])
iqr = q3 - q1
flag_z = z > 3
flag_iqr = ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).to_numpy()
iso = IsolationForest(contamination=0.01, random_state=42).fit(X)
flag_iso = iso.predict(X) == -1

main = pd.DataFrame([score("z-score (|z| > 3) on order value", flag_z),
                     score("IQR rule on order value", flag_iqr),
                     score("isolation forest (contamination 0.01, 5 features)", flag_iso)])
print(main.to_string(index=False))

sens = pd.DataFrame([score(f"isolation forest, contamination {c}",
                           IsolationForest(contamination=c, random_state=42).fit(X).predict(X) == -1)
                     for c in (0.005, 0.01, 0.02)])
print(sens.to_string(index=False))

# evidence for the deployment paragraph
mask_truth = orders["order_id"].isin(present).to_numpy()
skew = stats.skew(v)
print(f"skewness of order_value_inr: {skew:.2f}")
print(f"mean/std with all rows: {v.mean():.0f} / {v.std(ddof=0):.0f} ; "
      f"without the injected anomalies: {v[~mask_truth].mean():.0f} / {v[~mask_truth].std(ddof=0):.0f}")
print(f"z-score cut-off (mean + 3 std) = {v.mean() + 3 * v.std(ddof=0):.0f} ; "
      f"smallest injected value = {v[mask_truth].min():.0f} ; largest normal value = {v[~mask_truth].max():.0f}")

write_section("anomaly", "## Anomaly detection\n\n"
              f"Cleaned orders (training and test together, {len(orders)} rows); missing numeric values were filled with the median. "
              f"Truth: {len(present)} of the {len(truth)} injected abnormal baskets listed in anomaly_truth.csv are present in the cleaned data. "
              "Precision = true positives / flagged; recall = true positives / "
              "injected anomalies present.\n\n" + md(main) + "\n")
write_section("contamination", "## Isolation forest sensitivity\n\n" + md(sens) + "\n\n"
              f"Skewness of order_value_inr on these orders: {skew:.2f}. Mean and standard deviation of order value: "
              f"{v.mean():.0f} / {v.std(ddof=0):.0f} with all rows and {v[~mask_truth].mean():.0f} / {v[~mask_truth].std(ddof=0):.0f} "
              f"without the injected anomalies.\n")