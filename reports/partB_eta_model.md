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

<!-- BEGIN regularised -->
## Regularised linear models (Ridge, Lasso, ElasticNet)

Penalty chosen by exhaustive grid search with 5-fold CV on the training set (shuffle, seed 42): alpha on a log grid of 13 values from 1e-4 to 100 (ElasticNet also tries l1_ratio 0.2, 0.5, 0.8). Features use drop='first' dummies.

### Ridge

Best: {'alpha': 1.0}; CV RMSE 5.4240; validation RMSE 5.4224.

| alpha | cv_rmse_mean |
|---|---|
| 1.0000 | 5.4240 |
| 0.3162 | 5.4240 |
| 0.1000 | 5.4240 |
| 0.0316 | 5.4240 |
| 0.0100 | 5.4241 |
| 0.0032 | 5.4241 |
| 0.0010 | 5.4241 |
| 0.0003 | 5.4241 |
| 0.0001 | 5.4241 |
| 3.1623 | 5.4241 |
| 10.0000 | 5.4253 |
| 31.6228 | 5.4356 |
| 100.0000 | 5.4928 |

### Lasso

Best: {'alpha': 0.01}; CV RMSE 5.4194; validation RMSE 5.4145.

| alpha | cv_rmse_mean |
|---|---|
| 0.0100 | 5.4194 |
| 0.0032 | 5.4213 |
| 0.0316 | 5.4225 |
| 0.0010 | 5.4230 |
| 0.0003 | 5.4237 |
| 0.0001 | 5.4239 |
| 0.1000 | 5.4622 |
| 0.3162 | 5.8501 |
| 1.0000 | 6.3791 |
| 3.1623 | 8.8785 |
| 10.0000 | 13.5031 |
| 31.6228 | 14.5551 |
| 100.0000 | 14.5551 |

### ElasticNet

Best: {'alpha': 0.0031622776601683794, 'l1_ratio': 0.8}; CV RMSE 5.4224; validation RMSE 5.4178.

(top 8 of 39 combinations)

| alpha | l1_ratio | cv_rmse_mean |
|---|---|---|
| 0.0032 | 0.8000 | 5.4224 |
| 0.0010 | 0.8000 | 5.4232 |
| 0.0010 | 0.5000 | 5.4237 |
| 0.0003 | 0.8000 | 5.4238 |
| 0.0003 | 0.5000 | 5.4239 |
| 0.0001 | 0.8000 | 5.4240 |
| 0.0003 | 0.2000 | 5.4240 |
| 0.0001 | 0.5000 | 5.4240 |

### Coefficients set exactly to zero

Ridge: 0 of 31. Lasso: 11 of 31: num__items, num__hour_sin, num__rest_rating, num__rest_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza, cat__distance_band_short. ElasticNet: 2 of 31.
A zeroed dummy means that category is no different from the baseline category.

<!-- END regularised -->

<!-- BEGIN trees -->
## Tree ensembles

Random forest (200 trees, min_samples_leaf=10): out-of-bag R2 = 0.8378 on the 80% part; R2 on the 20% ETA validation split = 0.8349; validation RMSE = 5.8141; 5-fold CV RMSE = 5.8537.

XGBoost with early stopping on the same validation split: best iteration = 179; validation RMSE = 5.5228; CV RMSE (fixed 180 trees, no early stopping inside CV) = 5.5466.

Five most important features of the random forest by two methods:

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase |
|---|---|---|---|---|
| 1 | num__distance_km | 0.7000 | num__distance_km | 10.2132 |
| 2 | num__avg_prep_min | 0.1287 | num__avg_prep_min | 2.8643 |
| 3 | cat__weather_clear | 0.0567 | cat__weather_clear | 1.4892 |
| 4 | num__rider_load | 0.0272 | num__is_peak | 0.6898 |
| 5 | num__is_peak | 0.0247 | num__rider_load | 0.6686 |

<!-- END trees -->



## My notes on regularisation and the tree models


1. The forest and XGBoost did not beat the linear model. Linear CV RMSE was 5.42, XGBoost 5.55 and the forest 5.85. That's normal here, because delivery time in this data is mostly a straight-line function of distance weather and so on, so a linear model suits it.
2. And secondly OOB R² (0.8378) and validation R² (0.8349) are very close. That means the forest isn't overfitting. 



### Ridge, Lasso and ElasticNet

I tried Ridge, Lasso and ElasticNet. For each one I tested 13 penalty values and picked the best using 5-fold cross-validation. The best values were alpha = 1.0 for Ridge, 0.01 for Lasso, and 0.0032 for ElasticNet (with l1_ratio 0.8). All three gave almost the same error as normal linear regression (CV RMSE about 5.42). This is because the linear model was not overfitting much, so the penalty had little to fix.
Lasso set 11 of the 31 coefficients to exactly zero. These were: items, hour_sin, rest_rating, rest_freq, the cities Delhi, Mumbai and Pune, cash on delivery, wallet, the Pizza cuisine, and the short distance band. A zero for a category means it is no different from its baseline category. For example, cash on delivery and wallet do not change delivery time compared with card. This matches my Part A test, where the cities also did not differ. Ridge made no coefficient zero, and ElasticNet made 2 of 31 zero.
Lasso can make a weight exactly zero because its penalty keeps pushing small weights down by a fixed amount until they reach zero. Ridge only shrinks a weight by a share of its size, so the weight gets very small but never exactly zero.

### Random forest and XGBoost

The random forest had an out-of-bag R2 of 0.8378 and an R2 of 0.8349 on the 20% validation split. These are very close, so the forest is not overfitting. Its CV RMSE was 5.85 and its validation RMSE was 5.81. XGBoost stopped early at iteration 179 (validation RMSE 5.52, CV RMSE 5.55), which means adding more trees after that did not improve the validation score. Neither tree model beat the linear regression (CV RMSE 5.42). I think this is because delivery time here depends mostly in a straight-line way on distance, weather and similar features, so a linear model fits it well. The trees have to approximate those straight lines with steps.

### Feature importance

Distance is the top feature in both rankings (impurity importance 0.70, and the error grows by 10.2 minutes of RMSE when it is shuffled). The restaurant's average prep time is second in both. Then comes weather, shown as the weather_clear column because the tree models use full one-hot encoding. Fourth and fifth place swap between rider_load and is_peak. The rankings can disagree because impurity importance is computed on training data and tends to favour features with many split points, while permutation importance shuffles one feature on held-out data and measures how much the error grows. Correlated features can also share importance between them.

<!-- BEGIN tuning -->
## Tuning

Exhaustive grid search (GridSearchCV, 5-fold) was used for Ridge, Lasso and ElasticNet (see above). A randomised search with 25 sampled configurations (RandomizedSearchCV, 5-fold CV, seed 42) was used for XGBoost.

Best XGBoost configuration: {'colsample_bytree': 0.8832, 'learning_rate': 0.0237, 'max_depth': 3, 'min_child_weight': 8, 'n_estimators': 591, 'subsample': 0.9754, 'random_state': 42, 'n_jobs': -1}; CV RMSE 5.5216; validation RMSE 5.5056.

Five best sampled configurations:

| colsample_bytree | learning_rate | max_depth | min_child_weight | n_estimators | subsample | cv_rmse_mean |
|---|---|---|---|---|---|---|
| 0.8832 | 0.0237 | 3 | 8 | 591 | 0.9754 | 5.5216 |
| 0.9522 | 0.1324 | 2 | 5 | 233 | 0.7826 | 5.5285 |
| 0.9400 | 0.1009 | 2 | 7 | 506 | 0.8675 | 5.5318 |
| 0.9161 | 0.1291 | 3 | 7 | 140 | 0.9660 | 5.5412 |
| 0.6162 | 0.1479 | 3 | 3 | 162 | 0.9583 | 5.5439 |

<!-- END tuning -->

<!-- BEGIN final -->

## Final model, test results and error analysis

Chosen by lowest cross-validated RMSE: **Lasso** with parameters {'alpha': 0.01}.

- Baseline (training mean) test RMSE: 14.7496 minutes
- Final model test RMSE: 5.5786; MAE 4.1444; R2 0.8569 (FINAL row of the experiment log)
- Reduction against the baseline: 62.2% (target: at least 30%): met
- Validation RMSE of the chosen configuration (fit on the 80% part): 5.4145

Residual = actual minus predicted.

### Overall

| segment | n | residual_mean | residual_std | rmse |
|---|---|---|---|---|
| all test orders | 2392 | 0.0065 | 5.5797 | 5.5786 |

### By city

| segment | n | residual_mean | residual_std | rmse |
|---|---|---|---|---|
| Bengaluru | 518 | 0.0112 | 5.2899 | 5.2848 |
| Delhi | 450 | 0.1565 | 5.4834 | 5.4796 |
| Hyderabad | 426 | -0.0626 | 5.4307 | 5.4246 |
| Mumbai | 525 | 0.1914 | 5.4289 | 5.4271 |
| Pune | 473 | -0.2842 | 6.2478 | 6.2477 |

### By distance band (cut points 3 km and 6 km)

| segment | n | residual_mean | residual_std | rmse |
|---|---|---|---|---|
| short (<=3 km) | 950 | -0.0341 | 4.3490 | 4.3468 |
| medium (3-6 km) | 866 | -0.0737 | 4.9477 | 4.9454 |
| long (>6 km) | 485 | -0.0659 | 5.9310 | 5.9252 |
| distance missing | 91 | 1.5804 | 14.1641 | 14.1744 |

### Artefact

`models/eta_pipeline.joblib`, 0.00 MB, SHA-256: `43c4d622bf7814cd5fa42683ca655d7227f7aba2191eeccae561c8a3b9e659d5`. A model file must never be loaded from an untrusted source, because loading a pickle can run code.

<!-- END final -->


## My notes on the final ETA model

### Choosing the model

I chose the final model only by cross-validated RMSE and did not look at the test set. Lasso (alpha = 0.01) had the lowest CV RMSE (5.42). The tuned XGBoost from the randomised search with 25 configurations was slightly worse (5.52). And so the simple linear model won while it is also easy to explain and its file is tiny.

### Result in plain 

On the test set the final model has an RMSE of 5.58 minutes, so a typical estimate is off by about 5.6 minutes. Predicting the average for every order gives 14.75 minutes, so my model is 62.2% better and the 30% target is met. And the R2 is 0.857.

### Does the error grow with distance?

Yes it does grow . The RMSE is 4.35 minutes for short trips (up to 3 km), 4.95 for medium trips (3 to 6 km) and 
5.93 for long trips (over 6 km). So the app should show a time range for longer trips, for example "40 to 50 minutes", and not one exact number.

### Limitations

The model is least reliable for orders where the distance is missing (91 test orders, RMSE 14.17). There the distance had to be filled with the training median and distance is the strongest feature, so those predictions are about as bad as the baseline. The app should either always capture distance or show a wide range when it is missing. Also this data is synthetic, so real-world results could be different.

## Feature pipeline notes

The restaurant frequency counts which is rest_freq are computed once from the whole training set and stored inside the first step of the saved pipeline, build_features. They use no target values, so computing them once on the whole training set does not leak anything. For the linear models I used drop="first" dummies. The design matrix including the intercept has 32 columns and rank 32, so it is full rank and the coefficients can be interpreted.
