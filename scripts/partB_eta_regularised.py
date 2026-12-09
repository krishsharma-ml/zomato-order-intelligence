import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold

from src.features import build_pipeline, eta_split, get_freq_counts
from src.eta_utils import log_run, md, rmse, write_section

train = pd.read_csv("data/train.csv")
y = train["delivery_time_min"]
freq = get_freq_counts(train)
tr80, val20 = eta_split(train)
folds = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(-4, 2, 13)          # 13 values on a log grid

specs = {
    "Ridge": (Ridge(), {"model__alpha": alphas}),
    "Lasso": (Lasso(max_iter=50000), {"model__alpha": alphas}),
    "ElasticNet": (ElasticNet(max_iter=50000),
                   {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
}

report = "## Regularised linear models (Ridge, Lasso, ElasticNet)\n\n" \
         "Penalty chosen by exhaustive grid search with 5-fold CV on the training set " \
         "(shuffle, seed 42): alpha on a log grid of 13 values from 1e-4 to 100 " \
         "(ElasticNet also tries l1_ratio 0.2, 0.5, 0.8). Features use drop='first' dummies.\n\n"
fitted = {}
for i, (name, (model, grid)) in enumerate(specs.items(), start=1):
    gs = GridSearchCV(build_pipeline(model, freq, linear=True), grid, cv=folds,
                      scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(train, y)
    fitted[name] = gs.best_estimator_
    cv_m = -gs.best_score_
    cv_s = float(gs.cv_results_["std_test_score"][gs.best_index_])
    best = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}

    p = clone(gs.best_estimator_).fit(tr80, tr80["delivery_time_min"])
    val = rmse(val20["delivery_time_min"], p.predict(val20))
    log_run(f"{name.lower()}_01", name, best, cv_m, cv_s, val, "grid search, drop='first' dummies")
    print(f"{name:10s} best={best}  cv_rmse={cv_m:.4f} (+/-{cv_s:.4f})  val_rmse={val:.4f}")

    res = pd.DataFrame(gs.cv_results_["params"])
    res.columns = [c.replace("model__", "") for c in res.columns]
    res["cv_rmse_mean"] = -gs.cv_results_["mean_test_score"]
    res = res.sort_values("cv_rmse_mean")
    shown = res if name != "ElasticNet" else res.head(8)
    report += f"### {name}\n\nBest: {best}; CV RMSE {cv_m:.4f}; validation RMSE {val:.4f}.\n\n" \
              + ("(top 8 of 39 combinations)\n\n" if name == "ElasticNet" else "") \
              + md(shown) + "\n\n"

# which coefficients does Lasso set exactly to zero?
for name in ["Ridge", "Lasso", "ElasticNet"]:
    names = fitted[name]["prep"].get_feature_names_out()
    coef = fitted[name]["model"].coef_
    zero = [n for n, c in zip(names, coef) if c == 0.0]
    print(f"{name}: {len(zero)} of {len(coef)} coefficients are exactly zero")
    if name == "Lasso":
        print("Lasso zeroed:", zero)
        report += (f"### Coefficients set exactly to zero\n\nRidge: {sum(fitted['Ridge']['model'].coef_ == 0)} "
                   f"of {len(coef)}. Lasso: {len(zero)} of {len(coef)}: "
                   f"{', '.join(zero) if zero else 'none'}. ElasticNet: "
                   f"{sum(fitted['ElasticNet']['model'].coef_ == 0)} of {len(coef)}.\n"
                   "A zeroed dummy means that category is no different from the baseline category.\n")

write_section("regularised", report)