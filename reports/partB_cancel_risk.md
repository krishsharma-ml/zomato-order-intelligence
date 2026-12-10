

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

### Why accuracy and ROC-AUC are poor here
About 6.5% of orders are cancelled, so a model that always says "not cancelled" gets 93.4% accuracy while catching nothing. ROC-AUC is also flattered by the huge number of non-cancelled orders. PR-AUC looks only at how well the rare class is found, and a model with no skill scores about 0.066, so it is the better headline metric.

### Leakage
When I added refund_issued and delivery_time_min the test ROC-AUC jumped to 0.9977. A cancelled order always gets a refund and the delivery time is only known after delivery, so neither exists at order time. I removed both.

### Default vs class weights
The default logistic regression has precision 0.667 but recall of only 0.089, so it caught 14 of 157 cancellations. With class weights recall rose to 0.726 (114 caught), but precision fell to 0.164 and there were 583 false alarms. The PR-AUC stayed about the same (0.336 and 0.331), because weighting only changes where the cut-off sits and not how well the orders are ranked.

### Probability vs class
The model outputs a probability and the class label comes from comparing it with a threshold which is  0.5 by default. Three real cancellations had probabilities of 0.48, 0.45 and 0.44, so the label said "not cancelled" even though the model was fairly worried about them. Two other orders had probabilities of 0.84 and 0.75 and were correctly flagged. This is why I will pick the threshold by cost and not use 0.5.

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
