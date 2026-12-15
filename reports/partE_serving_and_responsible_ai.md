

<!-- BEGIN title -->
# Part E: serving, MLOps and responsible AI

<!-- END title -->

<!-- BEGIN drift -->
## Drift detection

Reference = data/train.csv. PSI uses 10 bins on the reference quantiles (duplicate edges dropped, so the real number of bins is shown; 1e-4 added to empty bins); a single bin gives PSI 0. Weather PSI uses the categories clear, rain, heavy_rain and missing. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. prep_time_min is monitored as a data input but is not a model feature.

### (a) Training data vs the test set

| feature | role | ks_statistic | ks_p_value | psi | bins | flag |
|---|---|---|---|---|---|---|
| items | model feature | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |
| order_value_inr | model feature | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |
| distance_km | model feature | 0.0142 | 0.8471 | 0.0031 | 10 | no drift |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |
| rider_load | model feature | 0.0048 | 1.0000 | 0.0009 | 5 | no drift |
| promo_used | model feature | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather (4 categories) | model feature | - | - | 0.0007 | 4 | no drift |

### (b) Training data vs a shifted test set (distance_km + 4, heavy_rain raised to 25% of rows)

| feature | role | ks_statistic | ks_p_value | psi | bins | flag |
|---|---|---|---|---|---|---|
| items | model feature | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |
| order_value_inr | model feature | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |
| distance_km | model feature | 0.6178 | 0.0000 | 4.8945 | 10 | significant drift |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |
| rider_load | model feature | 0.0048 | 1.0000 | 0.0009 | 5 | no drift |
| promo_used | model feature | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather (4 categories) | model feature | - | - | 0.2326 | 4 | significant drift |

<!-- END drift -->


## My notes on drift

### What the two tables show
When I compared the training data with the test set, nothing had drifted. Every PSI was below 0.004, and none was close to 0.2. So the test set looks like the training data.

Then I made a shifted copy of the test set. I added 4 km to every distance and raised heavy_rain to 25% of the rows. In that copy, distance_km had a PSI of 4.89 and a KS statistic of 0.62, so it is flagged as significant drift. The weather PSI was 0.23, which is also above 0.2, so it is flagged too. The other features (items, order value, prep time, rider load and promo used) showed no drift, which is what I expected because I did not change them.

prep_time_min is watched as a data input, but it is not a model feature. promo_used has only two values, so its bin edges collapse into one bin, and its PSI is 0 by definition.

### Retraining rule
If any model feature has a PSI above 0.2 in two checks in a row, or the cancel-risk PR-AUC on recent orders drops below twice the positive rate, we retrain the models on fresh data and run the release gates again before releasing them. If the PSI is between 0.1 and 0.2, we only keep watching that feature and look for the cause.