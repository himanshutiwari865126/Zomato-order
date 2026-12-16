# Part B Stage 2 - Cancellation-risk classifier

## 1. Framing and imbalance
Positive class: `cancelled = 1`.

| set | completed | cancelled | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

A dummy that never predicts a cancellation has test accuracy **0.9344** yet catches nothing. A no-skill ranking has PR-AUC **0.0656** (the positive rate). Accuracy rewards predicting the majority class, and ROC-AUC can look healthy because the huge number of true negatives keeps the false-positive rate small. PR-AUC looks only at how well the rare positives are found and how many flags are wrong, which is what operations pays for.

## 2. Leakage audit

Logistic regression with `refund_issued` and `delivery_time_min` added: test ROC-AUC **0.9977** (reporting figure). `refund_issued` is set after the outcome (every cancelled order is refunded), and `delivery_time_min` exists only once an order has been delivered. Neither exists at order time, so both are removed.

| column | status | reason |
|---|---|---|
| refund_issued | excluded | written after the outcome |
| delivery_time_min | excluded | known only after delivery |
| cancelled | target | the label |
| order_id | excluded | identifier |
| customer_id | excluded | identifier |
| prep_time_min | excluded | not measured at order time (same decision as Stage 1) |
| rider_load | kept | assumed known from dispatch at order time (same as Stage 1) |

## 3. Logistic regression at 0.5 (test)

| model | TN | FP | FN | TP | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| default | 2228 | 7 | 144 | 13 | 0.65 | 0.0828 | 0.1469 |
| class_weight=balanced | 1650 | 585 | 43 | 114 | 0.1631 | 0.7261 | 0.2664 |

Class weights move the decision boundary towards catching positives: recall rises and precision falls. Hand-computed precision, recall and F1 matched the library.

Class versus probability for five test orders (`predict` is the probability cut at 0.5):

| order_id | predicted_class | predicted_probability |
|---|---|---|
| 100376 | 0 | 0.0193 |
| 105045 | 0 | 0.1986 |
| 105272 | 0 | 0.0113 |
| 104708 | 0 | 0.0073 |
| 101619 | 1 | 0.5261 |

## 4. Five approaches, stratified 5-fold CV on training data

| approach | precision | recall | f1 | pr_auc | roc_auc | ap_fold_std |
|---|---|---|---|---|---|---|
| a_logreg | 0.5135 | 0.0511 | 0.0925 | 0.2642 | 0.7792 | 0.0356 |
| b_logreg_weighted | 0.1525 | 0.6854 | 0.2494 | 0.2525 | 0.7769 | 0.0294 |
| c_logreg_smote | 0.1545 | 0.687 | 0.2522 | 0.2528 | 0.7752 | 0.0305 |
| d_random_forest_weighted | 0.1748 | 0.607 | 0.2713 | 0.2498 | 0.7758 | 0.0354 |
| e_xgboost_weighted | 0.1673 | 0.6693 | 0.2675 | 0.2768 | 0.7853 | 0.0267 |

SMOTE is a step of an `imblearn` Pipeline, so it runs when a training fold is fitted and never on the validation fold or test set.

Best by mean PR-AUC: **e_xgboost_weighted**. It leads the second (a_logreg) by 0.0126, fold standard deviation 0.0267: a near-tie, so the order between them is not reliable; the stated criterion is applied anyway.

## 5. Decision tree and pruning

| tree | depth | leaves | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|---|---|
| unpruned | 21 | 748 | 1 | 0.0823 | 0.9177 |
| pruned | 4 | 15 | 0.2136 | 0.2102 | 0.0034 |

The unpruned tree memorises the training data. Pruning ({'model__max_depth': 4, 'model__min_samples_leaf': 25}, chosen by CV) narrows the train-test gap. Root Gini by hand = 0.122292, equal to the library value within 1e-9.

Pruned tree rules (numeric values are standardised):

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Threshold by business cost

FN costs INR 120, FP costs INR 15. Thresholds 0.05 to 0.95 (step 0.01) were swept on out-of-fold training probabilities; lowest cost at **0.60**.

| threshold | cost |
|---|---|
| 0.05 | 13955.9 |
| 0.1 | 13145.4 |
| 0.15 | 11936.7 |
| 0.2 | 10450.5 |
| 0.25 | 9277.8 |
| 0.3 | 8081.63 |
| 0.35 | 7355.77 |
| 0.4 | 6662.83 |
| 0.45 | 6228.57 |
| 0.5 | 5868 |
| 0.55 | 5632.84 |
| 0.6 | 5541.91 |
| 0.65 | 5748.85 |
| 0.7 | 5905.62 |
| 0.75 | 6170.57 |
| 0.8 | 6656.56 |
| 0.85 | 7177.05 |
| 0.9 | 7702.24 |
| 0.95 | 7851.17 |

| threshold_rule | threshold | cost_inr_per_1000 | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| chosen | 0.6 | 5474.5 | 0.5541 | 0.2175 | 1922 | 313 | 70 | 87 |
| default 0.5 | 0.5 | 5574.83 | 0.6943 | 0.1775 | 1730 | 505 | 48 | 109 |

Test PR-AUC 0.3430, ROC-AUC 0.8015. Flags from a class-weighted or resampled model are not calibrated probabilities, so the best threshold is far from the textbook 15/(15+120) = 0.11.

## 7. SHAP explanation (XGBoost)

Global importance (mean |SHAP|, log-odds):

| feature | mean_abs_shap |
|---|---|
| rider_load | 0.4373 |
| distance_km | 0.4225 |
| payment_mode_cod | 0.394 |
| order_value_inr | 0.3918 |
| promo_used | 0.1991 |

Numeric `model_input_value` is standardised; dummies are 0/1. Base value plus SHAP sum equals the raw margin within 1e-4 for each order.

**highest risk** (order 107570): base 0.0490, raw margin 2.7464, base + SHAP sum 2.7464.

| feature | shap_log_odds | model_input_value |
|---|---|---|
| distance_km | 0.8057 | 2.4005 |
| weather_heavy_rain | 0.6506 | 1 |
| payment_mode_cod | 0.4767 | 1 |

For operations: this order (10.66 km, rider load 3.0, heavy_rain weather, pays by cod, basket INR 1353, promo no) is scored as highest risk mainly because the trip distance pushes the risk up, whether there is heavy rain pushes the risk up, whether it is cash on delivery pushes the risk up.

**median risk** (order 109670): base 0.0490, raw margin -0.7864, base + SHAP sum -0.7864.

| feature | shap_log_odds | model_input_value |
|---|---|---|
| rating | -0.4598 | 2.1266 |
| rider_load | 0.3721 | 0.7169 |
| order_value_inr | -0.2913 | -0.1522 |

For operations: this order (4.81 km, rider load 3.0, clear weather, pays by upi, basket INR 605, promo no) is scored as median risk mainly because the restaurant's rating pushes the risk down, the rider's current queue pushes the risk up, the basket value pushes the risk down.

**lowest risk** (order 107391): base 0.0490, raw margin -3.0532, base + SHAP sum -3.0532.

| feature | shap_log_odds | model_input_value |
|---|---|---|
| rider_load | -0.5795 | -0.7059 |
| distance_km | -0.5498 | -0.7529 |
| promo_used | -0.5071 | 1.538 |

For operations: this order (2.11 km, rider load 1.0, clear weather, pays by upi, basket INR 509, promo yes) is scored as lowest risk mainly because the rider's current queue pushes the risk down, the trip distance pushes the risk down, whether a promo was used pushes the risk down.

## 8. Artefacts
`models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.
