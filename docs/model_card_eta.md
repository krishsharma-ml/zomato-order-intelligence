# Model card: delivery-time (ETA) model

## Intended use
Show a customer an estimated delivery time when an order is placed. For use inside the order-intelligence service only; not for
rider pay, penalties or any decision about a person. Longer trips should be shown as a time range.

## Model
Lasso regression (alpha 0.01) in a scikit-learn pipeline whose first step is build_features. File: models/eta_pipeline.joblib.
Chosen by lowest 5-fold cross-validated RMSE among 22 candidate runs (experiments/experiment_log.csv). Never load the file from an untrusted source.

## Training data
9,568 training orders (80% of the cleaned orders) from a synthetic generator (seed 2026); no real customers or real Zomato data.
Features: items, order_value_inr, distance_km, rider_load, promo_used, hour, hour_sin, hour_cos, is_peak, rest_rating, avg_prep_min, price_tier, rest_freq, dist_x_rain, dist_x_heavy_rain, city, weather, payment_mode, cuisine, distance_band. prep_time_min is excluded because it is only known after cooking; rider_load is used.

## Metrics (test set, 2,392 orders)
- Test RMSE 5.579 minutes (baseline: predicting the training mean gives 14.750; 62.2% better)
- Test MAE 4.144 minutes; R2 0.857

### By segment (RMSE in minutes)

| segment | orders | rmse |
|---|---|---|
| city: Bengaluru | 518 | 5.2848 |
| city: Delhi | 450 | 5.4796 |
| city: Hyderabad | 426 | 5.4246 |
| city: Mumbai | 525 | 5.4271 |
| city: Pune | 473 | 6.2477 |
| distance: short (<=3 km) | 950 | 4.3468 |
| distance: medium (3-6 km) | 866 | 4.9454 |
| distance: long (>6 km) | 485 | 5.9252 |
| distance missing | 91 | 14.1744 |

## Limitations
Least reliable when distance_km is missing (the median is substituted and distance is the strongest feature). The error grows with distance.
Trained on synthetic data covering four months in five cities; real traffic, festivals or new cities could behave differently.
Weather is taken as given and is not forecast.

## Ethical considerations
The model uses city but no personal attributes of the customer. Errors are similar across cities (see the table), but Pune is the highest.
A wrong estimate can disappoint a customer, so shown times should include a range. No identifiers are stored with predictions.
