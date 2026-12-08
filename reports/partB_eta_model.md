# Part B Stage 1: delivery-time (ETA) model

## Problem framing
- Business goal: show customers a delivery time they can trust.
- ML problem: regression, target `delivery_time_min`.
- Success metric: RMSE (in minutes). It punishes big misses more than small ones.
- Baseline: predict the training mean for every order. Test RMSE = 14.7496.
- Success criterion: final test RMSE must be at least 30% lower, so 10.3247 or less.

## Leakage register

| Column | Used? | Reason |
|---|---|---|
| delivery_time_min | no | it is the target |
| order_id | no | identifier, no predictive meaning |
| customer_id | no | identifier |
| cancelled | no | known only after the order outcome |
| refund_issued | no | recorded after the order outcome |
| prep_time_min | no | actual kitchen time, only known after cooking; avg_prep_min (restaurant average) is used instead |
| rider_load | yes | known when the estimate is computed |
| restaurant_id | replaced | turned into a training-set frequency count |
| order_ts | replaced | turned into hour, peak flag, sine and cosine |



## Why leakage is dangerous
Leakage means the model gets information that would not exist when the real estimate is shown to the customer. For example: if I used refund_issued then the model would look very accurate in testing, but in real life that column does not exist yet at order time, so we cannot know that in advance. The same goes for prep_time_min, because the real kitchen time is only known after the food is cooked. So the good score would be fake, and the model would do much worse once it is actually used.

<!-- BEGIN linear -->
## Linear regression

5-fold CV RMSE = 5.4241 (std 0.1724); validation RMSE = 5.4230 minutes.

Three largest coefficients by absolute value. Numeric features are standardised, so the meaning column converts them back to minutes per original unit. Dummy coefficients are differences from the dropped baseline category.

| feature | fitted_coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.1183 | +14.118 min compared with the baseline category (weather = clear) |
| num__distance_km | 11.2537 | +4.151 min for each +1 unit of distance_km, others fixed |
| cat__weather_rain | 5.9481 | +5.948 min compared with the baseline category (weather = clear) |

Baseline (dropped) categories: city = Bengaluru, weather = clear, payment_mode = card, cuisine = Biryani, distance_band = long

<!-- END linear -->

<!-- BEGIN knn -->
## k-nearest neighbours: choosing k

Odd k from 3 to 31, 5-fold cross-validation on the training set (shuffle, seed 42).

| k | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|
| 3 | 8.0689 | 0.2514 | 7.7646 |
| 5 | 7.6096 | 0.2666 | 7.2675 |
| 7 | 7.4214 | 0.2729 | 7.1418 |
| 9 | 7.3352 | 0.2821 | 7.1094 |
| 11 | 7.2883 | 0.2760 | 7.0693 |
| 13 | 7.2469 | 0.2734 | 7.0123 |
| 15 | 7.2403 | 0.2753 | 7.0123 |
| 17 | 7.2480 | 0.2724 | 7.0355 |
| 19 | 7.2730 | 0.2664 | 7.0570 |
| 21 | 7.2878 | 0.2732 | 7.0714 |
| 23 | 7.3011 | 0.2778 | 7.0797 |
| 25 | 7.3201 | 0.2762 | 7.0937 |
| 27 | 7.3246 | 0.2709 | 7.1124 |
| 29 | 7.3400 | 0.2692 | 7.1342 |
| 31 | 7.3483 | 0.2676 | 7.1420 |

Best k by mean CV RMSE: 15.

<!-- END knn -->


## My notes on the linear and kNN models

The three biggest coefficients in the linear regression are heavy rain, distance and rain. Heavy rain adds about 14.1 minutes compared with the baseline category, which is clear weather. Each extra kilometre of distance adds about 4.15 minutes . The raw coefficient was 11.25 because the feature is standardised, so I divided it by the feature's scale. Rain adds about 5.9 minutes compared with clear weather. These effects make sense, because bad weather and longer distances slow delivery down.

I tried every odd k from 3 to 31 with 5-fold cross-validation on the training set only. The error went down until k = 15 (CV RMSE 7.24) and then slowly went up again. A very small k follows noise in single orders and a very large k averages too many different orders, so I chose k = 15.

The linear model (CV RMSE 5.42) did better than the best kNN (7.24). Its validation RMSE (5.42) is almost the same as its CV RMSE, so it is not overfitting.

