import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.model_selection import KFold, RandomizedSearchCV
from xgboost import XGBRegressor

from src.features import build_pipeline, eta_split, get_freq_counts
from src.eta_utils import log_run, md, rmse, write_section

train = pd.read_csv("data/train.csv")
y = train["delivery_time_min"]
freq = get_freq_counts(train)
tr80, val20 = eta_split(train)
folds = KFold(n_splits=5, shuffle=True, random_state=42)

dist = {
    "model__n_estimators": randint(100, 600),
    "model__learning_rate": uniform(0.02, 0.18),
    "model__max_depth": randint(2, 7),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": randint(1, 10),
}
base = build_pipeline(XGBRegressor(random_state=42, n_jobs=-1), freq, linear=False)
rs = RandomizedSearchCV(base, dist, n_iter=25, cv=folds, random_state=42, n_jobs=1,
                        scoring="neg_root_mean_squared_error")
rs.fit(train, y)

best = {}
for k, v in rs.best_params_.items():
    k = k.replace("model__", "")
    best[k] = int(v) if isinstance(v, (int, np.integer)) else round(float(v), 4)
best.update({"random_state": 42, "n_jobs": -1})

cv_m = -rs.best_score_
cv_s = float(rs.cv_results_["std_test_score"][rs.best_index_])
p = clone(rs.best_estimator_).fit(tr80, tr80["delivery_time_min"])
val = rmse(val20["delivery_time_min"], p.predict(val20))
log_run("xgb_tuned_01", "XGBRegressor", best, cv_m, cv_s, val,
        "randomised search, 25 sampled configurations, no early stopping inside CV")
print("best params:", best)
print(f"XGBoost tuned: cv_rmse={cv_m:.4f} (+/-{cv_s:.4f})  val_rmse={val:.4f}")

res = pd.DataFrame(rs.cv_results_["params"])
res.columns = [c.replace("model__", "") for c in res.columns]
res["cv_rmse_mean"] = -rs.cv_results_["mean_test_score"]
res = res.sort_values("cv_rmse_mean").head(5).round(4)
write_section("tuning", "## Tuning\n\n"
              "Exhaustive grid search (GridSearchCV, 5-fold) was used for Ridge, Lasso and ElasticNet (see above). "
              "A randomised search with 25 sampled configurations (RandomizedSearchCV, 5-fold CV, seed 42) was used for XGBoost.\n\n"
              f"Best XGBoost configuration: {best}; CV RMSE {cv_m:.4f}; validation RMSE {val:.4f}.\n\n"
              "Five best sampled configurations:\n\n" + md(res) + "\n")
              