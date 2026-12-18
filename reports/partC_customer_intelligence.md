

<!-- BEGIN segmentation -->
# Part C: customer segmentation, anomaly detection and recommendation

## K-Means segmentation

The four behavioural columns of customers.csv were standardised. K-Means (n_init=10, seed 42) was run for K = 2 to 7. WSS is the within-cluster sum of squares. The Dunn index is computed from its definition: the minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster.

| K | wss | wss_drop_from_previous_K | dunn_index |
|---|---|---|---|
| 2 | 3587.0425 | - | 0.1740 |
| 3 | 900.6426 | 2686.3999 | 0.3342 |
| 4 | 811.7905 | 88.8521 | 0.0108 |
| 5 | 741.7513 | 70.0392 | 0.0138 |
| 6 | 702.1487 | 39.6027 | 0.0282 |
| 7 | 667.2131 | 34.9356 | 0.0282 |

Highest Dunn index at K = 3. Chosen K = 3.

<!-- END segmentation -->

<!-- BEGIN profiles -->
## Segment profiles (original, unscaled means)

| cluster_id | segment | size | share_pct | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 | 18.8000 | 5.0800 | 647.2700 | 0.1500 | 0.4000 | Promote premium late-night menus and make sure riders and kitchens are staffed after 10 pm. |
| 1 | Occasional budget buyers | 842 | 46.8000 | 3.0600 | 280.6200 | 0.1000 | 0.0500 | Use a re-engagement push (small first-order-of-the-week discount) to raise their order frequency. |
| 2 | Frequent promo hunters | 620 | 34.4000 | 9.0100 | 421.3100 | 0.4500 | 0.1000 | Send targeted promo codes and loyalty offers; they order often and respond to discounts, so protect margin with minimum basket values. |

<!-- END profiles -->

<!-- BEGIN pca -->
## PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The explained-variance ratios sum to 1.000000. Components needed to keep 95% of the variance: 3.

Centroids in the first two principal components:

| segment | PC1 | PC2 |
|---|---|---|
| Late-night big spenders | 1.4340 | 2.2305 |
| Occasional budget buyers | -1.5106 | 0.0398 |
| Frequent promo hunters | 1.2697 | -1.2700 |

<!-- END pca -->


## My notes on Customer Segmentation Analysis


### Finding the Elbow

I ran K-Means for K = 2 through 7 across the four standardized features. As expected, the within-cluster sum of squares (WSS) drops with every increase in K because adding more groups forces a tighter fit to the data. The steepest drop happens between K = 2 and K = 3 (roughly 2,686). After that, the improvements level off sharply—dropping by just 89 from 3 to 4, 70 from 4 to 5, and around 40 and 35 after that. That puts the elbow clearly at K = 3, showing that adding more segments brings very little extra value.

### Why I Chose K = 3

Both evaluation metrics point to the same choice. While the WSS elbow sits at K = 3, the Dunn index also peaks here at 0.334—well above every other value we tested (which ranged between 0.011 and 0.174). At K = 4 and higher, the Dunn index falls to roughly 0.01–0.03, meaning the cluster boundaries start overlapping. K = 3 gives us the right balance of tight internal grouping and clean separation between personas.

### Customer Segments and Recommended Actions

1. Frequent promo hunters (620 customers, 34.4%): They order around 9 times a month and rely heavily on discounts (0.45 promo share). I would target them with loyalty perks and promo codes tied to a minimum basket value so we keep them engaged without hurting margins.
2. Late-night big spenders (338 customers, 18.8%): They bring in the highest average basket (INR 647) and place a large share of their orders late at night (0.40 late-night share). I would feature premium late-night menus for this group and ensure we have enough kitchen and rider coverage after 10 pm.
3. Occasional budget buyers (842 customers, 46.8%): They order only about 3 times a month with smaller baskets (INR 281) and rarely use promos. I would use small, low-cost re-engagement offers to nudge them toward ordering a bit more frequently.

### PCA Validation and Limitations

The first principal component captures 53.4% of the variance and the second captures 40.5%, preserving 93.9% of the total variation in two dimensions (it takes 3 components to cross the 95% mark, and all ratios sum to 1). Plotting the segments shows the three cluster centroids sitting far apart across PC1 and PC2, which backs up the separation we saw in the Dunn index.
The main limitation of PCA here is that it only captures straight-line combinations of the features, so it misses any curved relationships in the data. Also, compressing four features into two dimensions still leaves out 6.1% of the variance, meaning a 2D plot hides some finer differences between customers.

<!-- BEGIN recommender -->
## Item-based collaborative filtering

Matrix sparsity: 0.9179 (19694 ratings out of 3000 x 80 possible).

Method: 20% of the ratings were held out at random (seed 42). Each user's ratings were mean-centred with that user's training mean; item-item cosine similarity was computed between the centred restaurant columns (unrated = 0). A rating for user u and restaurant i = u's mean + sum(similarity x centred rating) / sum(|similarity|) over u's (at most) 10 most similar rated restaurants with positive similarity (ties: smaller restaurant_id). No positive-similarity neighbour: u's mean; a user with no training rating: the global training mean.

| predictor | test_rmse |
|---|---|
| global mean | 1.1751 |
| item-based | 1.0055 |

Top 5 restaurants per user (similarities and user means refitted on all ratings; restaurants the user already rated are excluded; ties broken by smaller restaurant_id):

| user_id | rank | restaurant_id | predicted_rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.4691 |
| 1 | 2 | 58 | 2.3439 |
| 1 | 3 | 56 | 2.2886 |
| 1 | 4 | 46 | 2.2824 |
| 1 | 5 | 6 | 2.2787 |
| 2 | 1 | 42 | 4.7815 |
| 2 | 2 | 68 | 4.7236 |
| 2 | 3 | 10 | 4.6988 |
| 2 | 4 | 8 | 4.6801 |
| 2 | 5 | 59 | 4.6446 |
| 3 | 1 | 1 | 4.0000 |
| 3 | 2 | 11 | 4.0000 |
| 3 | 3 | 12 | 4.0000 |
| 3 | 4 | 13 | 4.0000 |
| 3 | 5 | 14 | 4.0000 |

<!-- END recommender -->

<!-- BEGIN anomaly -->
## Anomaly detection

Cleaned orders (training and test together, 11960 rows); missing numeric values were filled with the median. Truth: 120 of the 120 injected abnormal baskets listed in anomaly_truth.csv are present in the cleaned data. Precision = true positives / flagged; recall = true positives / injected anomalies present.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score (|z| > 3) on order value | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order value | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (contamination 0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

<!-- END anomaly -->

<!-- BEGIN contamination -->
## Isolation forest sensitivity

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr on these orders: 10.46. Mean and standard deviation of order value: 1019 / 2721 with all rows and 759 / 432 without the injected anomalies.

<!-- END contamination -->


## My notes on Anomaly Detection and the Recommender

## Which method I would deploy ?
I would deploy the z-score rule on order value. In my table it has precision 1.00, recall 1.00 and F1 1.00, which is better than the IQR rule (precision 0.77) and the isolation forest (F1 0.975, and it depends on the contamination setting). The conditions where a z-score fails are present here: order value is strongly skewed  and the skewness is 10.46 . The 120 extreme baskets inflate the mean and standard deviation , std 2,721 instead of 432 without them respectively. It only works because the injected baskets are huge: the cut-off is INR 9,183 and the smallest anomaly is 14,264. Milder anomalies between about 2,000 and 9,000 would be missed, so in real use I would add a robust rule like IQR.

## Isolation forest: changing the contamination

Contamination is the share of orders I tell the model to flag. When I set it to 0.005, it flagged 60 orders and all of them were real anomalies, but it found only half of them (recall 0.50). When I set it to 0.02, it flagged 240 orders and found all 120 anomalies, but half of the flags were wrong (precision 0.50). At 0.01 it flagged 120 orders and got 0.975 for both precision and recall, because 0.01 is the true share of anomalies here. In real data I would not know the right value, so this setting is a weakness.

## Recommender

About 92% of the rating table is empty (sparsity 0.9179), because most users rated only a few restaurants. On the test ratings, the global-mean predictor has an RMSE of 1.1751 and the item-based predictor has 1.0055, so the item-based one is better. Guessing the same average for everyone is weak when each user has so few ratings. The item-based method uses how similar restaurants are, so it can still find what a user likes from only a few ratings. User 3 has only 3 ratings, so all predictions equal that user's mean (4.0). The list is then decided by the tie-break rule, which picks the smaller restaurant id.  