import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from src.features import get_freq_counts, build_pipeline, eta_split, NUMERIC, CATEGORICAL

rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train["delivery_time_min"], test["delivery_time_min"]

# Task 1: baseline = training mean for every order (test figure is a reporting number only)
base_rmse = rmse(y_te, np.full(len(y_te), y_tr.mean()))
print("baseline test RMSE:", round(base_rmse, 4))
print("target RMSE (30% lower):", round(0.7 * base_rmse, 4))

freq = get_freq_counts(train)

# Task 2: rank check of the linear-family design matrix (drop='first')
pipe = build_pipeline(LinearRegression(), freq, linear=True)
pipe.fit(train, y_tr)
X = np.asarray(pipe[:-1].transform(train))
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print("design matrix columns + intercept:", X.shape[1] + 1, "| rank:", rank)
assert rank == X.shape[1] + 1, "design matrix is rank deficient"

# quick sanity check on the ETA validation split (not the test set)
tr80, val20 = eta_split(train)
p2 = build_pipeline(LinearRegression(), get_freq_counts(train), linear=True)
p2.fit(tr80, tr80["delivery_time_min"])
print("linear regression validation RMSE:", round(rmse(val20["delivery_time_min"], p2.predict(val20)), 4))
print("numeric features:", len(NUMERIC), "| categorical features:", len(CATEGORICAL))
