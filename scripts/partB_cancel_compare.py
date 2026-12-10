import json
from functools import partial

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.eta_utils import md, write_section
from src.features import build_features, build_pipeline, get_freq_counts, make_preprocessor

REPORT = "reports/partB_cancel_risk.md"
write_section = partial(write_section, path=REPORT)

train = pd.read_csv("data/train.csv")
y = train["cancelled"]
freq = get_freq_counts(train)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # the same folds for every approach
spw = float((y == 0).sum() / (y == 1).sum())

scoring = {"precision": make_scorer(precision_score, zero_division=0),
           "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}

approaches = {
    "a) logistic regression, default":
        build_pipeline(LogisticRegression(max_iter=1000), freq, linear=True),
    "b) logistic regression, class weights":
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True),
    # SMOTE is a step of an imblearn Pipeline: it runs only when fitting on a training fold
    "c) logistic regression + SMOTE (inside folds)":
        ImbPipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                     ("prep", make_preprocessor(linear=True)),
                     ("smote", SMOTE(random_state=42)),
                     ("model", LogisticRegression(max_iter=1000))]),
    "d) random forest, class weights":
        build_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                              random_state=42, n_jobs=-1), freq, linear=False),
    "e) XGBoost, scale_pos_weight":
        build_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                     colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                     random_state=42, n_jobs=-1), freq, linear=False),
}

rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y, cv=folds, scoring=scoring, n_jobs=1)
    rows.append({"approach": name,
                 "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                 "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(),
                 "pr_auc_fold_std": r["test_pr_auc"].std(), "roc_auc": r["test_roc_auc"].mean()})
    print(f"{name:48s} P={rows[-1]['precision']:.3f} R={rows[-1]['recall']:.3f} F1={rows[-1]['f1']:.3f} "
          f"PR-AUC={rows[-1]['pr_auc']:.4f} (+/-{rows[-1]['pr_auc_fold_std']:.4f}) ROC-AUC={rows[-1]['roc_auc']:.3f}")

df = pd.DataFrame(rows)
order = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best = order.iloc[0]
gap = float(order.iloc[0]["pr_auc"] - order.iloc[1]["pr_auc"])
tie = gap < float(best["pr_auc_fold_std"])
print("\nbest by mean CV PR-AUC:", best["approach"], round(best["pr_auc"], 4))
print(f"gap to second ({order.iloc[1]['approach']}): {gap:.4f}; fold std of the best: {best['pr_auc_fold_std']:.4f}; near-tie: {tie}")

json.dump({"best_approach": best["approach"]}, open("experiments/cancel_choice.json", "w"))
write_section("comparison", "## Five-approach comparison (stratified 5-fold CV on the training set)\n\n"
              "Folds: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), the same for every approach. "
              "Precision, recall and F1 are at the default 0.5 threshold. For approach (c) SMOTE is a step of an "
              "imblearn Pipeline, so it only oversamples the training part of each fold; the validation fold is never "
              f"oversampled. XGBoost uses scale_pos_weight = {spw:.2f} (negatives / positives).\n\n" + md(df) +
              f"\n\nBest by mean cross-validated PR-AUC: **{best['approach']}** ({best['pr_auc']:.4f}). "
              f"Gap to the second best: {gap:.4f}; fold standard deviation of the best: {best['pr_auc_fold_std']:.4f}. "
              + ("The two best means differ by less than one fold standard deviation, so this is a near-tie; "
                 "the stated criterion still picks the highest mean.\n" if tie else
                 "The gap is larger than one fold standard deviation.\n"))
                 