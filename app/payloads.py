import pandas as pd

USED_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
             "rider_load", "weather", "payment_mode", "promo_used"]


def row_to_payload(row):
    """One data/test.csv row -> the JSON body of /predict/*."""
    return {"restaurant_id": int(row["restaurant_id"]), "order_ts": str(row["order_ts"]), "city": str(row["city"]),
            "items": int(row["items"]), "order_value_inr": float(row["order_value_inr"]),
            "distance_km": float(row["distance_km"]), "rider_load": int(row["rider_load"]),
            "weather": str(row["weather"]), "payment_mode": str(row["payment_mode"]),
            "promo_used": int(row["promo_used"])}


def complete_rows(df, n=None):
    """Rows with no missing value in any column the models use (the API does not accept a missing weather)."""
    ok = df[USED_COLS].notna().all(axis=1)
    out = df[ok]
    return out if n is None else out.head(n)