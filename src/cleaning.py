import numpy as np
import pandas as pd

MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def load_raw():
    return pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])


def _miss(df):
    return int(df[MISS_COLS].isna().sum().sum())


def clean_orders(df):
    log = [("raw", len(df), _miss(df))]

    # cleaning step 1: exact duplicates
    df = df.drop_duplicates(keep="first").copy()
    log.append(("1 remove duplicates", len(df), _miss(df)))

    # cleaning step 2: standardise strings
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip()
    df["weather"] = df["weather"].replace({"NA": np.nan})
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip()
    log.append(("2 standardise strings", len(df), _miss(df)))

    # cleaning step 3: fix types
    v = (df["order_value_inr"].astype(str)
         .str.replace("INR", "", regex=False)
         .str.replace(",", "", regex=False).str.strip())
    df["order_value_inr"] = v.astype(float)
    ts = df["order_ts"].astype(str)
    iso = ts.str.match(r"^\d{4}-")
    a = pd.to_datetime(ts.where(iso), format="%Y-%m-%d %H:%M")
    b = pd.to_datetime(ts.where(~iso), format="%d/%m/%Y %H:%M")
    df["order_ts"] = a.fillna(b)
    log.append(("3 fix types", len(df), _miss(df)))

    # cleaning step 4: impossible values
    df = df[(df["items"] >= 1) & ~(df["distance_km"] < 0)].copy()
    log.append(("4 remove impossible values", len(df), _miss(df)))
    return df.reset_index(drop=True), log


def check_clean(df):
    assert not df.duplicated().any(), "duplicates remain"
    assert set(df["city"].unique()) == CITIES, "bad city values"
    assert (df["items"] >= 1).all(), "items < 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), "timestamp out of window"
    assert pd.api.types.is_float_dtype(df["order_value_inr"]), "order value not numeric"
    print("all cleaning assertions passed")


def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test


def impute_train_test(train, test):
    num = ["distance_km", "prep_time_min", "rider_load"]
    med = train[num].median()
    mode = train["weather"].mode()[0]
    out = []
    for d in (train, test):
        d = d.copy()
        d[num] = d[num].fillna(med)
        d["weather"] = d["weather"].fillna(mode)
        assert d[num + ["weather"]].isna().sum().sum() == 0
        out.append(d)
    return out[0], out[1]
    