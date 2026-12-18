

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

<!-- BEGIN fairness -->
## Fairness check by city

At the chosen cancel-risk threshold (0.11) on the test set. Selection rate = share of orders flagged; true-positive rate = share of real cancellations caught; false-positive rate = share of completed orders flagged.

| city | orders | cancellations | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1660 | 0.5152 | 0.1423 | 0.1977 |
| Delhi | 450 | 25 | 0.1356 | 0.4800 | 0.1153 | 0.1967 |
| Hyderabad | 426 | 29 | 0.1502 | 0.6552 | 0.1134 | 0.2969 |
| Mumbai | 525 | 29 | 0.2057 | 0.6207 | 0.1815 | 0.1667 |
| Pune | 473 | 41 | 0.1438 | 0.5122 | 0.1088 | 0.3088 |

- Demographic parity difference (max - min selection rate): 0.0702
- Equal-opportunity difference (max - min true-positive rate): 0.1752
- Selection ratio (lowest / highest selection rate): 0.6590 (below 0.80 is flagged: YES)

<!-- END fairness -->

<!-- BEGIN privacy -->
## Privacy classification of every column and key

| file | column_or_key | class | decision | reason |
|---|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier | pseudonymise before sharing | names one business and links to its orders |
| restaurants.csv | cuisine | non-identifying | keep | describes the restaurant, not a person |
| restaurants.csv | rating | non-identifying | keep | aggregate quality score |
| restaurants.csv | avg_prep_min | non-identifying | keep | business statistic |
| restaurants.csv | price_tier | non-identifying | keep | business statistic |
| customers.csv | customer_id | direct identifier | pseudonymise; never log | one id per person |
| customers.csv | city | quasi-identifier | keep as a coarse field | with other fields it narrows down a person |
| customers.csv | monthly_orders | quasi-identifier | keep, generalise when shared | behaviour pattern can single out a person |
| customers.csv | avg_order_value_inr | quasi-identifier | keep, generalise when shared | behaviour pattern |
| customers.csv | promo_share | quasi-identifier | keep, generalise when shared | behaviour pattern |
| customers.csv | late_night_share | quasi-identifier | keep, generalise when shared | behaviour pattern |
| orders.csv | order_id | direct identifier | never log | points to one transaction |
| orders.csv | customer_id | direct identifier | pseudonymise; never log | one id per person |
| orders.csv | restaurant_id | direct identifier | pseudonymise before sharing | names one business |
| orders.csv | order_ts | quasi-identifier | keep, round to the hour when shared | exact time plus place can single out an order |
| orders.csv | city | quasi-identifier | keep as a coarse field | location proxy |
| orders.csv | items | non-identifying | keep | order size |
| orders.csv | order_value_inr | non-identifying | keep | amount only |
| orders.csv | distance_km | quasi-identifier | keep, bucket when shared | proxy for where the customer lives |
| orders.csv | prep_time_min | non-identifying | keep | kitchen statistic |
| orders.csv | rider_load | non-identifying | keep | operations statistic |
| orders.csv | weather | non-identifying | keep | public information |
| orders.csv | payment_mode | non-identifying | keep | category only, no account data |
| orders.csv | promo_used | non-identifying | keep | flag |
| orders.csv | delivery_time_min | non-identifying | keep | outcome |
| orders.csv | cancelled | non-identifying | keep | outcome |
| orders.csv | refund_issued | non-identifying | keep | outcome |
| anomaly_truth.csv | order_id | direct identifier | keep only for evaluation | points to one transaction |
| interactions.csv | user_id | direct identifier | pseudonymise before sharing | one id per rater |
| interactions.csv | restaurant_id | direct identifier | pseudonymise before sharing | names one business |
| interactions.csv | rating | non-identifying | keep | score only |
| tickets.csv | ticket_id | direct identifier | never log | points to one complaint |
| tickets.csv | text | quasi-identifier | mask personal data before storing | free text can contain names, phone numbers, addresses |
| tickets.csv | category | non-identifying | keep | label |
| help_center.json | doc_id | non-identifying | keep | policy identifier |
| help_center.json | text | non-identifying | keep | public policy text |
| golden_set.json | question | non-identifying | keep | synthetic test question |
| golden_set.json | expected_doc_id | non-identifying | keep | label |

Pseudonymisation replaces an identifier with a code (for example a salted hash) so that the person can only be re-identified with a separately kept key. Anonymisation removes or generalises the data irreversibly so that nobody can be re-identified, even with extra information.

Decision for prediction logs: they store **no identifiers at all** (no customer_id, order_id or raw request), only the timestamp, model version, endpoint, prediction, confidence and latency. The logs are used to monitor the service, which does not need to know who the customer is, and data that is never stored cannot leak.

<!-- END privacy -->

<!-- BEGIN oversight -->
## Human-oversight policy

The lower band edge is the cost-optimal threshold 0.11 from the Stage 2 sweep (flagging pays off above 15 / (120 + 15)). The upper edge 0.44 is the first threshold on the out-of-fold sweep at which at least half of the flagged orders really cancel, so a person's time is spent where a call is most likely to prevent a cancellation. Volumes are measured on the test set. Action cost uses the INR 15 confirmation cost from the brief for every flagged order; the extra cost of a human call is not given in the brief and is not included. Loss = cancellations x INR 120 if nothing is done (an upper bound on what an action can save).

| band | probability_range | action | orders_per_1000 | cancel_rate_in_band | cancellations_per_1000 | action_cost_inr_per_1000 | cancellation_loss_inr_per_1000 |
|---|---|---|---|---|---|---|---|
| low risk | below 0.11 | no action | 838.2107 | 0.0349 | 29.2642 | 0.0000 | 3511.7057 |
| medium risk | 0.11 to below 0.44 | proactive confirmation message | 150.0836 | 0.1978 | 29.6823 | 2251.2542 | 3561.8729 |
| high risk | 0.44 and above | human support call | 11.7057 | 0.5714 | 6.6890 | 175.5853 | 802.6756 |

<!-- END oversight -->

## My notes on fairness and human oversight

### Fairness by city
The model flags 20.6% of orders in Mumbai but only 13.6% in Delhi. The demographic parity difference is 0.070 and the equal-opportunity difference is 0.175 (Delhi catches 48% of its real cancellations, Hyderabad catches 66%). The selection ratio is 0.659, which is below 0.80, so this check is flagged.

Mumbai also has the most false alarms (false-positive rate 0.181, precision 0.167). So many confirmations sent in Mumbai were not needed. I did not find out why.

I need to be careful with this result. Each city has only 25 to 41 real cancellations in the test set, so a few orders can change these rates a lot. Part of the gap may just be noise. I would collect more data before acting on it.

**Mitigation and trade-off:** I could use a separate threshold for each city so the selection rates get closer. The trade-off is that the total cost goes up, because some cities would no longer use the cheapest threshold. With so few cancellations per city the thresholds would also be unstable. And it means treating customers differently by city, which needs a good reason.

### Human oversight
I set the bands from the cost sweep in Stage 2.
- **Below 0.11:** no action. This band holds about 838 of every 1,000 orders.
- **0.11 to 0.44:** the customer gets a confirmation message. This is about 150 orders per 1,000 and costs about INR 2,251 per 1,000 orders (INR 15 each).
- **0.44 and above:** a person calls the customer. This is only about 12 orders per 1,000, but 57% of them really cancel, so the person's time is spent where it helps most.

The low band still holds about 29 cancellations per 1,000 orders, which is roughly 45% of all of them. That is the price of using the cost-optimal threshold. The brief gives no cost for a human call, so it is not in my table.

## Serving summary

**API (app/main.py, FastAPI).** The endpoints are GET /, GET /health, GET /info, GET /metrics, POST /predict/eta, POST /predict/cancel-risk and POST /support/ask. Pydantic checks every request body (for example items must be at least 1 and weather must be clear, rain or heavy_rain). Both models are loaded once when the server starts. Both saved pipelines begin with `build_features`, so training and serving use the same code. tests/api_checks.py shows that the API gives the same answers as the offline pipelines (within 1e-9), that a bad body returns 422, and that an injection attempt is refused. The output is in docs/verification_log.md.

**Logging and metrics.** Each prediction writes one JSON line to logs/predictions.jsonl, which is not committed. The line has the timestamp, model version, endpoint, prediction, confidence and latency. No request body and no personal data is logged. mlops/monitoring.py keeps a counter (predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and the latency distribution. For 200 simulated requests the latency was P50 11.18 ms, P95 19.51 ms and P99 21.77 ms. The ETA log lines have a null confidence, because a regression model has no probability.

**Release gates.** mlops/pipeline_gates.py has three gates: data quality, model, and output. A normal run passes (exit status 0). When I fed it a copy of the training data with a constant distance_km, it blocked the release (exit status 1) and named the reason.

**Documentation.** docs/model_card_eta.md, docs/model_card_cancel_risk.md and docs/decisions.md (five decision records and a risk register). The run evidence is in docs/verification_log.md.