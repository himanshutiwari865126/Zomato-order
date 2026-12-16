# Part A - Data audit

Cleaned rows: **11960**. Split: 9568 training / 2392 test (seed 42, stratified on `cancelled`). Every fence, median, mode, skewness figure, correlation and test below uses the **training set only**; the test set only receives the training-set fences and fill values.

## Cleaning-step log

| step | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove exact duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| outlier flag (train) | 9568 | 1148 |
| outlier flag (test) | 2392 | 289 |
| imputation (train) | 9568 | 0 |
| imputation (test) | 2392 | 0 |

Outlier fences (training IQR): -589.0 to 2059.0 INR. Flagged rows: training **124**, test **30**. Flagged rows are kept because extreme baskets are the subject of Part C.

Training fill values: distance_km=3.56, prep_time_min=18.2, rider_load=2.0, weather=clear.

## Merged table: city x weather (training)

| city | weather | mean_delivery | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.063 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.051 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

## Orders above 60 minutes by city (training, %)

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

NumPy versus pandas maximum absolute difference: per-city percentage 0.00e+00, 5x3 matrix 1.07e-13.

## Skewness before and after log

| column | skew_raw | skew_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

Order value has a very long right tail (the large injected baskets), which the log transform greatly reduces but does not remove; delivery time is only moderately right-skewed and becomes close to symmetric after the log.

## Three features most correlated with delivery time

| feature | pearson_r |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.331 |

## Data-quality dimensions

| dimension | defect | affected_rows | fixed_by |
|---|---|---|---|
| accuracy | items = 0 or negative distance_km | 40 | step 4 |
| completeness | empty distance/prep/rider_load cells and text NA in weather (cells) | 1440 | step 2 (NA to missing); training-set imputation afterwards |
| consistency | day-first dates / city variants / values stored as text | 2400 / 1438 / 1200 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 (none found) | 0 | step 3 (checked by assertion) |

## Hypothesis tests (alpha = 0.05)

### 1. Delivery time, clear versus rain (500 rows each)
- Normality (Shapiro-Wilk). H0: the sample is normal. H1: it is not. Clear: W=0.9658, p=2.17e-09. Rain: W=0.9823, p=9.23e-06. At least one sample departs from normality, so a rank test is used.
- Mann-Whitney U test. H0: clear and rain delivery times come from the same distribution (equal means/typical values). H1: they differ. Statistic=89128.5, p=4e-15. Mean clear=51.50, rain=58.28 min.
- Decision: rain changes delivery time, so the estimate shown to customers must account for weather.

### 2. Delivery time across five cities (Kruskal-Wallis test)
- H0: all cities have the same typical delivery time. H1: at least one differs.
- Statistic=2.994, p=0.559.
- Decision: no city difference is detectable, so one delivery-time promise can be used across cities; this is not proof they are identical.

### 3. Payment mode and cancellation (chi-square test of independence)
- H0: payment mode and cancellation are independent. H1: they are associated.
- Chi-square=182.22, dof=3, p=2.92e-39.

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
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

- Decision: cancellation risk differs by payment mode, so payment mode is worth using when choosing which orders to confirm.
- An association is not causation: customers who choose a payment mode may differ in other ways (basket, location, habit) that drive cancellation.

### 4. 95% confidence interval for mean delivery time
- Mean=53.917, s=14.557, n=9568; interval = [53.625, 54.208] minutes.
- Interpretation: if we repeated the sampling many times and built an interval this way each time, about 95% of those intervals would contain the true mean.
- Type I error in test 1: concluding rain changes delivery time when it does not. Type II error: concluding we see no rain effect when rain really does change delivery time.
