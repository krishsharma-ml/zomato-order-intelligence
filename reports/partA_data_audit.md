# Part A: data audit

## Cleaning log

| step | rows | missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 fix types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 flag outliers (train 124 / test 30 flagged, kept) | 11960 | 1437 |
| 6 impute with training medians/mode | 11960 | 0 |

Outlier fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR) and all imputation values are computed on the training set only and applied to both sets. The test set is never used for any statistic below.

## Task 5: merge and group tables (training set)

Left joins with indicators `_merge_restaurant` and `_merge_customer`; no row was left_only.

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## Task 6: NumPy check

Boolean masks and axis operations, no row loops. Maximum absolute difference to pandas: 0.00e+00 (percentages) and 1.07e-13 (5 by 3 matrix).

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

## Task 7: exploratory analysis (training set)

### Skewness

| variable | skew_before_log | skew_after_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

### Three features most correlated with delivery_time_min

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

(IDs, the target and the outcome columns cancelled and refund_issued are excluded from this ranking.)

### Data-quality table

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | impossible values: items = 0 and distance_km < 0 | 40 | cleaning step 4 |
| completeness | missing cells in distance_km, prep_time_min, rider_load, weather (incl. text NA) | 1440 | step 2 (NA to missing); training medians/mode later |
| consistency | dd/mm/YYYY dates, city case/space/Bangalore, order value stored as text (rows with at least one) | 4408 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 | 0 | none needed |
| uniqueness (extra) | exact duplicate rows | 400 | cleaning step 1 |

## Task 8: hypothesis tests (training set, alpha = 0.05)

### Test 1: clear vs rain

Shapiro-Wilk on 500 sampled rows each: clear W = 0.9658, p = 2.175e-09; rain W = 0.9823, p = 9.232e-06. At least one sample departs from normality, so the rank-based Mann-Whitney U test is used instead of the t-test.

- H0: mean delivery time is the same in clear and rain weather
- H1: the means differ
- Test: Mann-Whitney U test on all clear (6759) and rain (2053) orders; statistic = 5216525.0000; p = 3.270e-65
- Decision: reject H0 - rainy-weather orders really take a different time, so the ETA must account for weather.
- Type I error: concluding rain changes delivery time when it does not. Type II error: missing a real weather effect.

### Test 2: five cities

- H0: mean delivery time is equal in all five cities
- H1: at least one city differs
- Test: Kruskal-Wallis test; statistic = 2.9936; p = 5.589e-01
- Decision: fail to reject H0 - the data show no city differences, so one ETA model for all cities is reasonable.

### Test 3: payment_mode vs cancelled (chi-square)

Observed:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- H0: payment mode and cancellation are independent
- H1: they are associated
- chi-square = 182.2249, dof = 3, p = 2.917e-39
- Decision: reject H0 - cancellation rates differ by payment mode.
- Association is not causation: other factors (for example order value or distance) may differ across payment modes and drive cancellations.

### Test 4: 95% confidence interval

mean = 53.9166, s = 14.5575, n = 9568; CI = 53.9166 +/- 1.96 x s/sqrt(n) = [53.6249, 54.2083] minutes.

Interpretation: if we repeated the sampling many times, about 95% of such intervals would contain the true mean; it does not mean there is a 95% chance this one interval contains it.


## My analysis

### Cleaning
The raw file had 12,400 rows. 400 of them were exact copies, and 40 had impossible values (0 items or a negative distance). After removing them, 11,960 rows were left.

The number of missing cells rose from 1,200 to 1,440. The reason is that weather contained the text "NA", and I changed it into real missing values. I split the data into training and test sets before calculating any medians or outlier limits, so the test set stayed unseen.

### Outliers and skew
124 training orders and 30 test orders were flagged as outliers by order value. I kept them, because Part C needs these large orders to find anomalies.

Order value is very skewed (10.58), and taking the log brings it down to 0.67. Delivery time is only slightly skewed (0.72), and after the log it is almost zero (-0.09).

### What affects delivery time
Distance has the strongest link with delivery time (r = 0.78). Prep time comes next (0.37), then the restaurant's average prep time (0.33). Weather matters too: orders in heavy rain take about 65 minutes, against about 51 minutes in clear weather.

### Test 1: clear vs rain
First I checked normality with the Shapiro-Wilk test. Both p-values were far below 0.05, so the data is not normal. That is why I used the Mann-Whitney U test and not a t-test.

The p-value was 3.27e-65, far below 0.05, so I reject H0. Rain changes delivery time, which means the ETA model needs weather as an input.

A Type I error here would mean saying that rain matters when it does not. A Type II error would mean missing a rain effect that is really there.

### Test 2: cities
The Kruskal-Wallis test gave p = 0.559, which is above 0.05, so I fail to reject H0. There is no evidence that delivery time differs between cities, so one ETA model for all five cities is fine.

### Test 3: payment mode and cancellation
The chi-square test gave p = 2.9e-39, so payment mode and cancellation are linked. Cash on delivery stands out: it had 247 cancelled orders where about 119 were expected. UPI, card and wallet all had fewer cancellations than expected.

This does not prove that cash on delivery causes cancellations. Those orders could also be bigger or farther away.

### Test 4: confidence interval
The average delivery time is 53.92 minutes, and the 95% confidence interval is [53.62, 54.21]. This means that if we repeated the sampling many times, about 95% of the intervals we calculate would contain the true average.
