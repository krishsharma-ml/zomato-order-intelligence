from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.features import build_features, build_pipeline, make_preprocessor


def make_cancel_pipeline(approach, freq, y):
    """Rebuild the winning approach (a to e) from its label in cancel_choice.json."""
    a = approach.strip()[0]
    if a == "a":
        return build_pipeline(LogisticRegression(max_iter=1000), freq, linear=True)
    if a == "b":
        return build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True)
    if a == "c":
        return ImbPipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                            ("prep", make_preprocessor(linear=True)),
                            ("smote", SMOTE(random_state=42)),
                            ("model", LogisticRegression(max_iter=1000))])
    if a == "d":
        return build_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                     class_weight="balanced", random_state=42, n_jobs=-1),
                              freq, linear=False)
    if a == "e":
        spw = float((y == 0).sum() / (y == 1).sum())
        return build_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                            random_state=42, n_jobs=-1), freq, linear=False)
    raise ValueError(approach)