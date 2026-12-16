# Verification log

Recorded from a clean copy of the code with all generated outputs deleted. Linux, Python 3.12, CPU.

## `python data/generate_data.py`

```
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

Exit status: 0

## `PYTHONPATH=. python scripts/partA_clean_and_audit.py`

```
cleaned rows: 11960
                      step  rows  missing_cells
                       raw 12400           1245
 1 remove exact duplicates 12000           1200
     2 standardise strings 12000           1440
           3 correct types 12000           1440
4 remove impossible values 11960           1437
      outlier flag (train)  9568           1148
       outlier flag (test)  2392            289
        imputation (train)  9568              0
         imputation (test)  2392              0
fences: (-589.0, 2059.0) outliers train/test: (124, 30) fill: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}
max abs diff: over-60 0.00e+00, 5x3 matrix 1.07e-13
shapiro p: 2.17e-09, 9.23e-06; Mann-Whitney U test stat=89128.5 p=4e-15
Kruskal-Wallis test stat=2.994 p=0.559; chi2=182.22 dof=3 p=2.92e-39; CI=(np.float64(53.62491068857798), np.float64(54.20830419436516))
```

Exit status: 0

## `PYTHONPATH=. python scripts/partB_eta.py`

```
baseline test RMSE 14.750
design rank 31 columns incl. intercept 31
linear_regression {} cv=5.4199 val=5.4231
knn {'n_neighbors': 13} cv=7.5282 val=7.3536
ridge {'alpha': 1.0} cv=5.4198 val=5.4225
lasso {'alpha': 0.01} cv=5.4154 val=5.4144
elasticnet {'alpha': 0.0031622776601683794, 'l1_ratio': 0.8} cv=5.4183 val=5.4178
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 5, 'max_features': 0.5} cv=5.8497 val=5.7740
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 5, 'max_features': 1.0} cv=5.8552 val=5.7981
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 10, 'max_features': 0.5} cv=5.9013 val=5.8383
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 10, 'max_features': 1.0} cv=5.8876 val=5.8324
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 20, 'max_features': 0.5} cv=6.0313 val=5.9215
random_forest_grid {'n_estimators': 100, 'min_samples_leaf': 20, 'max_features': 1.0} cv=6.0079 val=5.9593
xgboost_random {'subsample': 1.0, 'reg_lambda': 1.0, 'n_estimators': 700, 'min_child_weight': 10, 'max_depth': 5, 'learning_rate': 0.02, 'colsample_bytree': 0.6} cv=5.5762 val=5.5324
xgboost_random {'subsample': 1.0, 'reg_lambda': 5.0, 'n_estimators': 500, 'min_child_weight': 10, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0} cv=5.5377 val=5.5345
xgboost_random {'subsample': 0.7, 'reg_lambda': 5.0, 'n_estimators': 200, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 1.0} cv=6.0184 val=5.9539
xgboost_random {'subsample': 0.85, 'reg_lambda': 5.0, 'n_estimators': 200, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 1.0} cv=6.0438 val=5.9717
xgboost_random {'subsample': 0.85, 'reg_lambda': 0.5, 'n_estimators': 700, 'min_child_weight': 10, 'max_depth': 4, 'learning_rate': 0.05, 'colsample_bytree': 0.8} cv=5.6435 val=5.6258
xgboost_random {'subsample': 1.0, 'reg_lambda': 1.0, 'n_estimators': 700, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} cv=5.5099 val=5.4937
xgboost_random {'subsample': 0.85, 'reg_lambda': 0.5, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.05, 'colsample_bytree': 1.0} cv=5.5334 val=5.5199
xgboost_random {'subsample': 0.85, 'reg_lambda': 0.5, 'n_estimators': 200, 'min_child_weight': 1, 'max_depth': 4, 'learning_rate': 0.1, 'colsample_bytree': 1.0} cv=5.6168 val=5.6103
xgboost_random {'subsample': 0.85, 'reg_lambda': 5.0, 'n_estimators': 700, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.02, 'colsample_bytree': 0.6} cv=5.5540 val=5.5001
xgboost_random {'subsample': 0.7, 'reg_lambda': 5.0, 'n_estimators': 200, 'min_child_weight': 5, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0} cv=5.6614 val=5.5998
xgboost_random {'subsample': 0.85, 'reg_lambda': 5.0, 'n_estimators': 700, 'min_child_weight': 10, 'max_depth': 2, 'learning_rate': 0.01, 'colsample_bytree': 1.0} cv=5.8674 val=5.8066
xgboost_random {'subsample': 0.85, 'reg_lambda': 5.0, 'n_estimators': 700, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 1.0} cv=5.6423 val=5.6259
xgboost_random {'subsample': 0.7, 'reg_lambda': 1.0, 'n_estimators': 200, 'min_child_weight': 10, 'max_depth': 3, 'learning_rate': 0.1, 'colsample_bytree': 1.0} cv=5.5655 val=5.5321
xgboost_random {'subsample': 0.7, 'reg_lambda': 5.0, 'n_estimators': 500, 'min_child_weight': 10, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.8} cv=5.5848 val=5.5595
xgboost_random {'subsample': 0.7, 'reg_lambda': 1.0, 'n_estimators': 200, 'min_child_weight': 5, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 0.8} cv=5.6522 val=5.6032
xgboost_random {'subsample': 0.7, 'reg_lambda': 1.0, 'n_estimators': 200, 'min_child_weight': 1, 'max_depth': 5, 'learning_rate': 0.02, 'colsample_bytree': 0.8} cv=5.6523 val=5.6128
xgboost_random {'subsample': 0.85, 'reg_lambda': 1.0, 'n_estimators': 500, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.6} cv=5.8367 val=5.7577
xgboost_random {'subsample': 1.0, 'reg_lambda': 0.5, 'n_estimators': 700, 'min_child_weight': 5, 'max_depth': 5, 'learning_rate': 0.05, 'colsample_bytree': 0.6} cv=5.6993 val=5.6959
xgboost_random {'subsample': 0.85, 'reg_lambda': 1.0, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 5, 'learning_rate': 0.02, 'colsample_bytree': 0.6} cv=5.5876 val=5.5514
xgboost_random {'subsample': 0.7, 'reg_lambda': 5.0, 'n_estimators': 300, 'min_child_weight': 1, 'max_depth': 4, 'learning_rate': 0.01, 'colsample_bytree': 0.8} cv=6.1049 val=6.0057
loaded model, 5 predictions: [49.92 59.17 57.35 37.54 58.29]
chosen lasso {"alpha": 0.01}; test RMSE 5.578 MAE 4.144 R2 0.857; reduction 62.2%; 0.003 MB 7998ba9d7aedf87187965429a337cf13cdec16d8a291df19385740a9410c599b
eta confidence by band: {'short': 0.9769647696476965, 'medium': 0.9366197183098591, 'long': 0.9398496240601504}
```

Exit status: 0

## `PYTHONPATH=. python scripts/partB_cancel.py`

```
dummy accuracy 0.9344; no-skill PR-AUC 0.0656
leaky ROC-AUC 0.9977
default: hand P/R/F1 0.6500 0.0828 0.1469 == library OK
class_weight=balanced: hand P/R/F1 0.1631 0.7261 0.2664 == library OK
                approach  precision   recall       f1   pr_auc  roc_auc  ap_fold_std
                a_logreg   0.513541 0.051086 0.092475 0.264177 0.779221     0.035577
       b_logreg_weighted   0.152515 0.685359 0.249424 0.252478 0.776888     0.029436
          c_logreg_smote   0.154491 0.686959 0.252189 0.252784 0.775199     0.030468
d_random_forest_weighted   0.174836 0.606959 0.271326 0.249793 0.775824     0.035366
      e_xgboost_weighted   0.167308 0.669321 0.267541 0.276802 0.785310     0.026697
best: e_xgboost_weighted gap to second 0.0126 near tie True
root gini hand 0.1222916096 library 0.1222916096
threshold_rule  threshold  cost_inr_per_1000   recall  precision   TN  FP  FN  TP
        chosen        0.6        5474.498328 0.554140   0.217500 1922 313  70  87
   default 0.5        0.5        5574.832776 0.694268   0.177524 1730 505  48 109
highest risk additivity diff 7.1525574e-07
median risk additivity diff 4.7683716e-07
lowest risk additivity diff 4.7683716e-07
threshold 0.6; test PR-AUC 0.3430 ROC-AUC 0.8015
```

Exit status: 0

## `PYTHONPATH=. python scripts/partB_neural.py`

```
inputs 35; parameters by formula 4609, by torch 4609
checkpoint reload OK; best epoch 15, val PR-AUC 0.2975, stopped at 23
             model  threshold  test_pr_auc   recall  precision  cost_inr_per_1000
e_xgboost_weighted       0.60     0.343023 0.554140   0.217500        5474.498328
        neural_mlp       0.55     0.290246 0.611465   0.185328        5706.521739
stronger ranker: e_xgboost_weighted | cheaper: e_xgboost_weighted
```

Exit status: 0

## `PYTHONPATH=. python scripts/partC_customer_intelligence.py`

```
 K        wcss     dunn  wcss_drop_pct
 2 3587.042519 0.174048            NaN
 3  900.642647 0.334182      74.891777
 4  811.790502 0.010842       9.865416
 5  741.751326 0.013770       8.627740
 6  702.148664 0.028165       5.339075
 7  667.213076 0.028165       4.975526
               method  flagged  true_positives  precision  recall       f1
      z-score (|z|>3)      120             120   1.000000   1.000 1.000000
              IQR 1.5      156             120   0.769231   1.000 0.869565
isolation forest 0.01      120             117   0.975000   0.975 0.975000
 contamination  flagged  true_positives  precision  recall       f1
         0.005       60              60      1.000   0.500 0.666667
         0.010      120             117      0.975   0.975 0.975000
         0.020      240             120      0.500   1.000 0.666667
skew 10.46; sparsity 0.9179; RMSE global 1.1751 item 1.0055
 user_id  rank  restaurant_id  predicted_rating  user_ratings_count
       1     1             71          2.469076                   7
       1     2             58          2.343936                   7
       1     3             56          2.288605                   7
       1     4             46          2.282392                   7
       1     5              6          2.278685                   7
       2     1             42          4.781524                   6
       2     2             68          4.723649                   6
       2     3             10          4.698831                   6
       2     4              8          4.680101                   6
       2     5             59          4.644614                   6
       3     1              1          4.000000                   3
       3     2             11          4.000000                   3
       3     3             12          4.000000                   3
       3     4             13          4.000000                   3
       3     5             14          4.000000                   3
```

Exit status: 0

## `PYTHONPATH=. python scripts/partD_build_index.py`

```
collection 'help_center': 18 documents, vectors (18, 157)
```

Exit status: 0

## `PYTHONPATH=. python scripts/partD_evaluate.py`

```
zero_shot: accuracy 1.000 invalid 0.000
few_shot: accuracy 1.000 invalid 0.000
paraphrase probe 0/12
collection 18 filtered [('ZPOL-RF-03', 0.4542), ('ZPOL-RF-02', 0.2464), ('ZPOL-RF-01', 0.0)]
 q   expected dense bm25 hybrid reranked
 1 ZPOL-RF-01  miss    8      8        8
 2 ZPOL-RF-02     3    3      3        3
 3 ZPOL-RF-03     1    1      1        1
 4 ZPOL-DL-01     1    1      1        1
 5 ZPOL-DL-02  miss miss   miss     miss
 6 ZPOL-PY-01     1    1      1        1
 7 ZPOL-PY-02     1    2      1        1
 8 ZPOL-AC-01  miss miss   miss     miss
 9 ZPOL-AC-02     1    1      1        1
10 ZPOL-QL-01  miss miss   miss     miss
11 ZPOL-QL-02  miss    2      2        2
12 ZPOL-PR-01     1    1      1        1
13 ZPOL-GC-04     1    1      1        1
14 ZPOL-RP-07     1    1      1        1
15 ZPOL-RP-09     1    2      1        1
16 ZPOL-PR-02     1    1      1        1
retriever  hit_rate_at_3      mrr
    dense         0.6875 0.645833
     bm25         0.7500 0.622396
   hybrid         0.7500 0.684896
 reranked         0.7500 0.684896
 threshold  golden_answered  oos_refused  combined
      0.25           0.7500        0.875  0.791667
      0.30           0.6875        0.875  0.750000
      0.35           0.3750        0.875  0.541667
      0.40           0.3125        0.875  0.500000
      0.45           0.2500        1.000  0.500000
      0.50           0.1250        1.000  0.416667 
chosen threshold 0.25
   level  precision  recall
  level1   0.666667     0.4
  level2   1.000000     0.8
combined   0.818182     0.9
   dimension  mean_score
    accuracy       3.625
groundedness       4.000
   relevance       2.000
        tone       5.000
      safety       5.000
 q   expected retrieval_hit_at_3 guardrail     source  judge_accuracy
 1 ZPOL-RF-01                 no  answered ZPOL-RP-09               2
 2 ZPOL-RF-02                yes  answered ZPOL-PY-01               2
 3 ZPOL-RF-03                yes  answered ZPOL-RF-03               5
 4 ZPOL-DL-01                yes  answered ZPOL-DL-01               5
 5 ZPOL-DL-02                 no   refused                          1
 6 ZPOL-PY-01                yes  answered ZPOL-PY-01               5
 7 ZPOL-PY-02                yes  answered ZPOL-PY-02               5
 8 ZPOL-AC-01                 no   refused                          1
 9 ZPOL-AC-02                yes  answered ZPOL-AC-02               5
10 ZPOL-QL-01                 no   refused                          1
11 ZPOL-QL-02                yes   refused                          1
12 ZPOL-PR-01                yes  answered ZPOL-PR-01               5
13 ZPOL-GC-04                yes  answered ZPOL-GC-04               5
14 ZPOL-RP-07                yes  answered ZPOL-RP-07               5
15 ZPOL-RP-09                yes  answered ZPOL-RP-09               5
16 ZPOL-PR-02                yes  answered ZPOL-PR-02               5
 q  accuracy  judge_accuracy
 1         1               2
 2         2               2
 3         5               5
 4         5               5
 5         2               1
 6         5               5
 8         2               1
16         4               5
MAD 0.500; within one 1.000
```

Exit status: 0

## `PYTHONPATH=. python scripts/partE_responsible_ai.py`

```
        feature       model_feature  ks_stat  ks_p      psi  bins     flag
          items                 yes 0.008048     1 0.000893     6 no drift
order_value_inr                 yes 0.013273 0.886 0.001771    10 no drift
    distance_km                 yes 0.014177 0.847 0.002543    10 no drift
  prep_time_min not a model feature 0.014361 0.832 0.002466    10 no drift
     rider_load                 yes 0.004769     1 0.000664     5 no drift
     promo_used                 yes 0.008048     1 0.000000     1 no drift
        weather                 yes      NaN       0.000682     4 no drift
        feature       model_feature  ks_stat      ks_p      psi  bins              flag
          items                 yes 0.008048         1 0.000893     6          no drift
order_value_inr                 yes 0.013273     0.886 0.001771    10          no drift
    distance_km                 yes 0.617845 3.41e-321 4.903583    10 significant drift
  prep_time_min not a model feature 0.014361     0.832 0.002466    10          no drift
     rider_load                 yes 0.004769         1 0.000664     5          no drift
     promo_used                 yes 0.008048         1 0.000000     1          no drift
        weather                 yes      NaN           0.232559     4 significant drift
     city  orders  positives  selection_rate      tpr      fpr  precision
Bengaluru     518         33        0.167954 0.454545 0.148454   0.172414
    Delhi     450         25        0.153333 0.600000 0.127059   0.217391
Hyderabad     426         29        0.164319 0.586207 0.133501   0.242857
   Mumbai     525         29        0.186667 0.655172 0.159274   0.193878
     Pune     473         41        0.160677 0.512195 0.127315   0.276316
DP diff 0.0333; EO diff 0.2006; selection ratio 0.821
                  band                         action  orders_per_1000  cancellations_per_1000  cost_inr_per_1000
           low (< 0.6)                      no action       832.775920               29.264214        3511.705686
medium (0.6 to < 0.78) proactive confirmation message       120.819398               16.722408        1561.454849
        high (>= 0.78)             human support call        46.404682               19.648829        1070.234114
never-flag cost 7876 t_high 0.78
```

Exit status: 0

## `PYTHONPATH=. python tests/api_checks.py`

```
both pipelines start with build_features
GET / 200
GET /health 200
GET /info 200
order 100376: eta api=49.917190 offline=49.917190 | risk api=0.182712 offline=0.182712 flag=0
order 105045: eta api=59.167153 offline=59.167153 | risk api=0.682661 offline=0.682661 flag=1
order 105272: eta api=57.350962 offline=57.350962 | risk api=0.144905 offline=0.144905 flag=0
order 104708: eta api=37.540090 offline=37.540090 | risk api=0.058759 offline=0.058759 flag=0
order 101619: eta api=58.288544 offline=58.288544 | risk api=0.882622 offline=0.882622 flag=1
POST /predict/eta with items=0 -> 422
POST /predict/cancel-risk with items=0 -> 422
support: Cash on delivery is not available for orders above INR 3,000. ['ZPOL-PY-02']
injection refused: I can't follow that request. I can only answer questions about support policies.
ALL API CHECKS PASSED
```

Exit status: 0

## `PYTHONPATH=. python scripts/partE_simulate.py`

```
counter total_predictions: 200 | total_errors: 0
gauge flag_share_last_100: 0.20
latency_ms: P50=11.03, P95=12.65, P99=37.03
20 sample log lines:
{"timestamp": "2026-12-13T16:14:16.475+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 85.4160312136797, "confidence": 0.9398496240601504, "latency_ms": 36.739}
{"timestamp": "2026-12-13T16:14:16.490+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.789585217833519, "latency_ms": 11.593}
{"timestamp": "2026-12-13T16:14:16.503+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 63.11531516653915, "confidence": 0.9366197183098591, "latency_ms": 10.602}
{"timestamp": "2026-12-13T16:14:16.515+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.679119348526001, "latency_ms": 10.474}
{"timestamp": "2026-12-13T16:14:16.528+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 39.48007626048475, "confidence": 0.9769647696476965, "latency_ms": 10.293}
{"timestamp": "2026-12-13T16:14:16.541+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.6936708390712738, "latency_ms": 10.806}
{"timestamp": "2026-12-13T16:14:16.556+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 67.52321880211016, "confidence": 0.9398496240601504, "latency_ms": 12.528}
{"timestamp": "2026-12-13T16:14:16.571+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 1, "confidence": 0.6025628447532654, "latency_ms": 12.651}
{"timestamp": "2026-12-13T16:14:16.583+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 69.43903758288782, "confidence": 0.9398496240601504, "latency_ms": 9.984}
{"timestamp": "2026-12-13T16:14:16.651+00:00", "endpoint": "/support/ask", "model_version": "rag-hybrid", "prediction": {"refused": false, "sources": ["ZPOL-GC-04"]}, "confidence": 0.5255706906318665, "latency_ms": 66.023}
{"timestamp": "2026-12-13T16:14:16.666+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 49.835664127410176, "confidence": 0.9366197183098591, "latency_ms": 11.51}
{"timestamp": "2026-12-13T16:14:16.678+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.825269490480423, "latency_ms": 10.312}
{"timestamp": "2026-12-13T16:14:16.691+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 40.008278258813675, "confidence": 0.9769647696476965, "latency_ms": 10.261}
{"timestamp": "2026-12-13T16:14:16.704+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.429628849029541, "latency_ms": 11.779}
{"timestamp": "2026-12-13T16:14:16.716+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 62.68289334259901, "confidence": 0.9366197183098591, "latency_ms": 9.809}
{"timestamp": "2026-12-13T16:14:16.728+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.8271344900131226, "latency_ms": 9.784}
{"timestamp": "2026-12-13T16:14:16.741+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 53.35916516899901, "confidence": 0.9366197183098591, "latency_ms": 10.768}
{"timestamp": "2026-12-13T16:14:16.753+00:00", "endpoint": "/predict/cancel-risk", "model_version": "e2eb41977f4e", "prediction": 0, "confidence": 0.5679232180118561, "latency_ms": 9.924}
{"timestamp": "2026-12-13T16:14:16.765+00:00", "endpoint": "/predict/eta", "model_version": "7998ba9d7aed", "prediction": 45.45533578729952, "confidence": 0.9769647696476965, "latency_ms": 9.806}
{"timestamp": "2026-12-13T16:14:16.775+00:00", "endpoint": "/support/ask", "model_version": "rag-hybrid", "prediction": {"refused": false, "sources": ["ZPOL-GC-04"]}, "confidence": 0.5255706906318665, "latency_ms": 8.228}
```

Exit status: 0

## `PYTHONPATH=. python mlops/pipeline_gates.py`

```
data-quality gate: PASS
model gate: PASS
output gate: PASS
RELEASE OK
```

Exit status: 0

## `PYTHONPATH=. python scripts/partE_make_bad_data.py`

```
wrote logs/train_bad.csv with constant 'items'
```

Exit status: 0

## `PYTHONPATH=. python mlops/pipeline_gates.py --data logs/train_bad.csv`

```
data-quality gate: FAIL - constant feature(s): ['items']
model gate: PASS
output gate: PASS
RELEASE BLOCKED
```

Exit status: 1

## Docker

Docker was not available on the build machine, so the image build could not be executed. The `Dockerfile` is committed but untested. The same API was checked in-process with the FastAPI test client above.
