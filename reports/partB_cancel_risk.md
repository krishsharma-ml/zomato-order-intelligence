

<!-- BEGIN diagnostics -->
# Part B Stage 2: cancellation-risk classifier

Business costs: a missed cancellation costs INR 120, a needless confirmation call costs INR 15. Positive class = cancelled (1).

## Class counts and baselines

| set | not_cancelled | cancelled | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

- Accuracy of the 'never cancelled' dummy on the test set: 0.9344
- PR-AUC of a no-skill classifier (equals the test positive rate): 0.0656

<!-- END diagnostics -->

<!-- BEGIN leakage -->
## Leakage demonstration

A plain logistic regression trained with refund_issued and delivery_time_min added to the features reaches a test ROC-AUC of 0.9977 (a reporting figure only). Both columns are removed from everything that follows.

### Leakage register additions (Stage 2)

| Column | Used? | Reason |
|---|---|---|
| refund_issued | no | recorded after the order outcome; every cancelled order gets a refund |
| delivery_time_min | no | only known after delivery, so unavailable at order time |
| cancelled | no | it is the target |
| order_id, customer_id | no | identifiers |
| prep_time_min | no | actual kitchen time, known only after cooking (same decision as Stage 1); avg_prep_min is used |
| rider_load | yes | known when the order is placed (same decision as Stage 1) |

<!-- END leakage -->

<!-- BEGIN logistic -->
## Logistic regression (leak-free features, threshold 0.5)

Confusion matrices are on the test set.

### Default

| index | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2228 | 7 |
| actual 1 | 143 | 14 |

### Class weights (balanced)

| index | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1652 | 583 |
| actual 1 | 43 | 114 |

### Metrics

| model | precision | recall | f1 | pr_auc | roc_auc |
|---|---|---|---|---|---|
| default | 0.6667 | 0.0892 | 0.1573 | 0.3358 | 0.8039 |
| class_weight=balanced | 0.1636 | 0.7261 | 0.2670 | 0.3314 | 0.8058 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the library values.

### Class prediction vs predicted probability (five test orders, default model)

| order_id | predicted_probability | class_prediction_at_0.5 | actual |
|---|---|---|---|
| 108498 | 0.8428 | 1 | 1 |
| 107570 | 0.7453 | 1 | 1 |
| 109950 | 0.4774 | 0 | 1 |
| 107428 | 0.4453 | 0 | 1 |
| 104808 | 0.4359 | 0 | 1 |

<!-- END logistic -->


## My notes on Stage 2 so far


### Why accuracy and ROC-AUC don't tell the real story

Only about 6.5% of orders get cancelled, so a lazy model that guesses "not cancelled" every time still hits 93.4% accuracy—and misses every single cancellation. ROC-AUC has a similar blind spot because the pile of normal orders hides what's happening on the minority side. PR-AUC is a better main score here since it zeroes in on cancellations, where a blind guess sits around 0.066.

### Data leakage

Throwing in refund_issued and delivery_time_min shot test ROC-AUC up to 0.9977. That's fake signal: cancelled orders always get refunded, and delivery time only exists after the order arrives. Neither is known at checkout, so I dropped both.

### Default model vs. class weights

Out of the box, logistic regression was picky—0.667 precision, but only 0.089 recall (14 out of 157 cancellations caught). Turning on class weights jumped recall to 0.726 (114 caught), at the cost of 0.164 precision and 583 false alarms. PR-AUC barely budged (0.336 vs. 0.331) because weighting mostly shifts where you draw the line rather than making the underlying ranking sharper.


### Moving Beyond the Default 0.5 Threshold

The model outputs a cancellation probability, which is converted into a final prediction using a default threshold of 0.5. Inspecting individual cases showed that three actual cancellations received scores of 0.48, 0.45, and 0.44—meaning the model flagged moderate risk, yet they were missed because they fell just under 0.5. By contrast, higher-risk orders at 0.84 and 0.75 were caught. In the next stage, the decision threshold will be tuned using business costs rather than relying on the default 0.5 cutoff.

<!-- BEGIN comparison -->
## Five-approach comparison (stratified 5-fold CV on the training set)

Folds: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), the same for every approach. Precision, recall and F1 are at the default 0.5 threshold. For approach (c) SMOTE is a step of an imblearn Pipeline, so it only oversamples the training part of each fold; the validation fold is never oversampled. XGBoost uses scale_pos_weight = 14.28 (negatives / positives).

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| a) logistic regression, default | 0.5121 | 0.0511 | 0.0926 | 0.2650 | 0.0352 | 0.7788 |
| b) logistic regression, class weights | 0.1526 | 0.6854 | 0.2495 | 0.2524 | 0.0298 | 0.7766 |
| c) logistic regression + SMOTE (inside folds) | 0.1541 | 0.6854 | 0.2515 | 0.2544 | 0.0324 | 0.7751 |
| d) random forest, class weights | 0.2035 | 0.5416 | 0.2954 | 0.2543 | 0.0336 | 0.7752 |
| e) XGBoost, scale_pos_weight | 0.1730 | 0.6151 | 0.2700 | 0.2643 | 0.0300 | 0.7725 |

Best by mean cross-validated PR-AUC: **a) logistic regression, default** (0.2650). Gap to the second best: 0.0007; fold standard deviation of the best: 0.0352. The two best means differ by less than one fold standard deviation, so this is a near-tie; the stated criterion still picks the highest mean.

<!-- END comparison -->

<!-- BEGIN tree -->
## Decision tree and pruning

| tree | depth | leaves | train_pr_auc | test_pr_auc | train_test_gap |
|---|---|---|---|---|---|
| unpruned (no depth limit) | 23 | 751 | 1.0000 | 0.0855 | 0.9145 |
| pruned (max_depth=4, min_samples_leaf=40) | 4 | 16 | 0.2145 | 0.2150 | -0.0005 |

Root node Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = 0.0654 gives 0.122292; the library reports 0.122292. They are equal within 1e-9 (asserted).

Pruned tree rules (depth at most 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.22
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.22
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- class: 0
```

<!-- END tree -->

<!-- BEGIN threshold -->
## Threshold chosen by business cost

Model: a) logistic regression, default. Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1000. Thresholds 0.05 to 0.95 in steps of 0.01 were swept on out-of-fold training predictions (5 stratified folds). Chosen threshold: **0.11** (saved in models/cancel_threshold.json). Every fifth value of the sweep:

| threshold | oof_cost_inr_per_1000 |
|---|---|
| 0.0500 | 6905.8319 |
| 0.1000 | 5698.6831 |
| 0.1100 | 5681.4381 |
| 0.1500 | 5883.6747 |
| 0.2000 | 6233.2776 |
| 0.2500 | 6408.8629 |
| 0.3000 | 6684.7826 |
| 0.3500 | 7023.4114 |
| 0.4000 | 7191.1580 |
| 0.4500 | 7325.9824 |
| 0.5000 | 7503.1355 |
| 0.5500 | 7639.5276 |
| 0.6000 | 7697.5334 |
| 0.6500 | 7761.8102 |
| 0.7000 | 7794.7324 |
| 0.7500 | 7805.7065 |
| 0.8000 | 7815.1129 |
| 0.8500 | 7813.5452 |
| 0.9000 | 7826.0870 |
| 0.9500 | 7851.1706 |

Test set, evaluated once with the fixed threshold:

| threshold | cost_inr_per_1000 | recall | precision | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|
| 0.1100 | 5392.9766 | 0.5541 | 0.2248 | 1935 | 300 | 70 | 87 |
| 0.5000 | 7217.8094 | 0.0892 | 0.6667 | 2228 | 7 | 143 | 14 |

For comparison, flagging no order costs 7876 and flagging every order costs 14015 INR per 1,000 test orders.

Saved pipeline: `models/cancel_pipeline.joblib`, 0.00 MB, SHA-256 `d3826f7e87b3f5dd56c672dd6b7cfe06059697c5de09748e79d2815edef76490`.

<!-- END threshold -->


### My notes on the five-approach comparison

The default logistic regression had the best mean cross-validated PR-AUC: 0.2650, so I picked it by the stated rule. But XGBoost was almost the same that is 0.2643. The gap is 0.0007 while one fold standard deviation is about 0.035 and so this is a near-tie and the ranking is not really decisive.
All five approaches have a similar ROC-AUC which is about 0.775 and so they rank orders about equally well. The real difference is the precision and recall at the 0.5 cut-off. The default model rarely flags an order (recall 0.05, precision 0.51). Class weights, SMOTE, the weighted random forest and scale_pos_weight all flag many more orders which is why  recall rises to 0.54 to 0.69 and precision drops to 0.15 to 0.20. They only move the operating point, and the threshold step will do that more directly using the business costs.
SMOTE creates synthetic cancelled orders by interpolating between real ones. I used it as a step of an imblearn pipeline, so it only runs on the training part of each fold. If it ran before the split, copies of validation orders would leak into training and the scores would look better than they really are.


## My notes on the tree and the threshold

### Decision tree
The unpruned tree grew to depth 23 with 751 leaves. It scored a PR-AUC of 1.000 on the training set but only 0.085 on the test set, so it memorised the training orders and is a very bad model on new orders. The pruned tree (max depth 4, at least 40 orders per leaf) has train and test PR-AUC of 0.2145 and 0.2150, so the gap disappeared. The numbers in the printed rules are standardised values because the features were scaled. Only one leaf predicts a cancellation: short distance, cash on delivery, a busy rider and a bigger order.

### Threshold
I chose the threshold from out-of-fold predictions on the training set only, which gave 0.11. This is far below 0.5 because the costs are not equal. A missed cancellation costs INR 120 and a needless call costs INR 15, so it is worth flagging an order once its cancel probability is above about 15 / (120 + 15) = 0.11.

### What it means for the business
On the test set the cost per 1,000 orders is INR 5,393 at the chosen threshold, against 7,218 at 0.5 and 7,876 if no order is flagged. So the cost threshold saves about INR 1,825 per 1,000 orders compared with 0.5. At 0.11 the model catches 87 of the 157 cancellations (recall 0.55), and the price is 300 needless confirmation calls (precision 0.22).

<!-- BEGIN shap -->
## SHAP explanations (XGBoost, tree explainer)

XGBoost with scale_pos_weight was fitted on the training set for this task only (the logistic regression is the model that is saved and served). SHAP values are in log-odds units on the raw model output; positive values push towards cancellation.

### Global importance: five features with the highest mean absolute SHAP value (test set)

| rank | feature | mean_abs_shap |
|---|---|---|
| 1 | num__rider_load | 0.5173 |
| 2 | num__order_value_inr | 0.4660 |
| 3 | num__distance_km | 0.4589 |
| 4 | cat__payment_mode_cod | 0.4405 |
| 5 | num__promo_used | 0.2552 |

### Three test orders

Base value + sum of the SHAP values equals the raw margin (predict with output_margin=True) within 1e-4; this was asserted for all three orders.

| case | order_id | predicted_probability | actual_cancelled | base_value | sum_of_shap | base_plus_sum | raw_margin |
|---|---|---|---|---|---|---|---|
| highest predicted risk | 106784 | 0.9651 | 1 | 0.1189 | 3.2002 | 3.3191 | 3.3191 |
| near the median | 101959 | 0.2683 | 0 | 0.1189 | -1.1219 | -1.0030 | -1.0030 |
| lowest predicted risk | 100533 | 0.0051 | 0 | 0.1189 | -5.3990 | -5.2802 | -5.2802 |

Top three feature contributions per order:

| case | feature | shap_value | direction |
|---|---|---|---|
| highest predicted risk | num__distance_km | 1.0571 | raises risk (+) |
| highest predicted risk | cat__payment_mode_cod | 0.6587 | raises risk (+) |
| highest predicted risk | num__rider_load | 0.5191 | raises risk (+) |
| near the median | num__distance_km | -0.6043 | lowers risk (-) |
| near the median | num__rider_load | 0.4224 | raises risk (+) |
| near the median | cat__payment_mode_cod | -0.3263 | lowers risk (-) |
| lowest predicted risk | num__order_value_inr | -1.5810 | lowers risk (-) |
| lowest predicted risk | num__rider_load | -1.0900 | lowers risk (-) |
| lowest predicted risk | num__rest_rating | -0.9948 | lowers risk (-) |

<!-- END shap -->


### My notes on SHAP

### What the global ranking says
The five features with the highest mean absolute SHAP value are rider load, order value, distance, cash on delivery and promo use. SHAP values are in log-odds and so a positive value pushes an order towards cancellation. Heavy rain is not in the top five on average because only about 8% of orders have it, but it still matters a lot for those orders.

### Three orders in plain words
1.Highest risk (order 106784, probability 0.97): the delivery is a long way, the customer pays cash on delivery and the rider already has many orders. All three push the risk up, so this order should get a confirmation call.
2.Near the median (order 101959, probability 0.27): the short distance and non-cash payment lower the risk, but a busy rider pushes it up, so the two roughly balance out.
3.Lowest risk (order 100533, probability 0.005):a small order value, a free rider and a good restaurant rating all push the risk down, so no action is needed.

###  Check
For each of these orders, the base value plus the sum of the SHAP values equals the raw model margin within 1e-4, so the explanation adds up exactly. The XGBoost model is only used for these explanations. The model that is saved and served is the logistic regression.

