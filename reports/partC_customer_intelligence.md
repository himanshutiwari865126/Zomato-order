# Part C - Segmentation, anomaly detection and recommendation

## 1. Segmentation

| K | wcss | dunn | wcss_drop_pct |
|---|---|---|---|
| 2 | 3587.04 | 0.174 |  |
| 3 | 900.643 | 0.3342 | 74.8918 |
| 4 | 811.79 | 0.0108 | 9.8654 |
| 5 | 741.751 | 0.0138 | 8.6277 |
| 6 | 702.149 | 0.0282 | 5.3391 |
| 7 | 667.213 | 0.0282 | 4.9755 |

**K = 3.** Within-cluster sum of squares falls 74.9% going from 2 to 3 clusters but only 9.9% from 3 to 4, so the elbow is at 3. The Dunn index at K=3 is 0.3342 (the highest value is at K=3); Dunn depends on single extreme point pairs, so it is read together with the elbow.

## 2. Segment profiles (unscaled means)

| segment | business_name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night diners | 338 | 5.076 | 647.268 | 0.1501 | 0.4016 | Offer a premium restaurant collection after 9 pm and make sure rider supply covers late hours. |
| 1 | Occasional budget customers | 842 | 3.063 | 280.618 | 0.1008 | 0.0545 | Send a time-limited second-order nudge with low-ticket meal combos. |
| 2 | Frequent deal seekers | 620 | 9.0079 | 421.314 | 0.4508 | 0.0974 | Replace blanket discounts with a capped loyalty reward and measure margin per order. |

## PCA

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1 |

Components needed for 95% of the variance: **3**.

Cluster centroids in PC1-PC2:

| segment | name | PC1 | PC2 |
|---|---|---|---|
| 0 | Premium late-night diners | 1.434 | 2.2305 |
| 1 | Occasional budget customers | -1.5106 | 0.0398 |
| 2 | Frequent deal seekers | 1.2697 | -1.27 |

Limitation: PCA only finds straight-line directions of maximum variance, which need not be the directions that separate customer groups. Its components mix all four behaviours, so they are harder to explain to marketing than the original columns.

## 3. Anomaly detection (all cleaned orders)

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score (\|z\|>3) | 120 | 120 | 1 | 1 | 1 |
| IQR 1.5 | 156 | 120 | 0.7692 | 1 | 0.8696 |
| isolation forest 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |

## 4. Sensitivity of the isolation forest

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1 | 0.5 | 0.6667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1 | 0.6667 |

Deploy **z-score (|z|>3)**: highest F1 (1.000; precision 1.000, recall 1.000) in the table above. A z-score rule fails when data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other. Skew is strong here (order value skew 10.5), but extremes are only about 1.0% of rows and the z-score rule reaches recall 1.000, so masking is not severe in this data. The perfect separation reflects injected baskets far above normal ones; real fraud would likely be subtler.

## 5. Item-based collaborative filtering

Sparsity: **0.9179** (19694 ratings, 3000 users x 80 restaurants). 80/20 random split, seed 42.

Neighbour rule: restaurants the user rated in training with positive similarity to the target, at most 10 highest (ties: smaller id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); no neighbour: user mean; unknown user: global mean.

| predictor | test_rmse |
|---|---|
| global mean | 1.1751 |
| item-based CF | 1.0055 |

The item-based predictor is lower. With 92% of cells empty, each user has only a few ratings, yet restaurant-to-restaurant similarity pools evidence from many users and recovers taste groups that one global average cannot.

Top 5 per user (refit on all ratings, already-rated restaurants excluded):

| user_id | rank | restaurant_id | predicted_rating | user_ratings_count |
|---|---|---|---|---|
| 1 | 1 | 71 | 2.4691 | 7 |
| 1 | 2 | 58 | 2.3439 | 7 |
| 1 | 3 | 56 | 2.2886 | 7 |
| 1 | 4 | 46 | 2.2824 | 7 |
| 1 | 5 | 6 | 2.2787 | 7 |
| 2 | 1 | 42 | 4.7815 | 6 |
| 2 | 2 | 68 | 4.7236 | 6 |
| 2 | 3 | 10 | 4.6988 | 6 |
| 2 | 4 | 8 | 4.6801 | 6 |
| 2 | 5 | 59 | 4.6446 | 6 |
| 3 | 1 | 1 | 4 | 3 |
| 3 | 2 | 11 | 4 | 3 |
| 3 | 3 | 12 | 4 | 3 |
| 3 | 4 | 13 | 4 | 3 |
| 3 | 5 | 14 | 4 | 3 |

A user with very few ratings gets many predictions equal to their mean, so the smaller-id tie-break decides the order.
