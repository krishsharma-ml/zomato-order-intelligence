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