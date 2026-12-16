# Part B Stage 1 - Delivery-time model

## 1. Problem framing
Brief: show customers a delivery time they can trust. ML problem: supervised regression of `delivery_time_min` from information available when the order is placed. Metric: RMSE (minutes), which punishes large misses, the ones that damage trust. Baseline: predict the training mean for everyone; test RMSE **14.750** min. Success criterion: at least 30% lower, i.e. at most **10.325** min.

## 2. Features and leakage register
`build_features` joins restaurant data, derives hour, peak flag (19-21), sine/cosine of hour, restaurant frequency, `distance_x_rain` and a distance band. Frequency counts are computed once on the whole training set; they use no target, so this does not leak labels into cross-validation. All imputation, scaling and encoding sit inside the pipeline.

| column | status | reason |
|---|---|---|
| order_id | excluded | identifier; carries no causal signal |
| customer_id | excluded | identifier; no customer-history feature was built |
| delivery_time_min | excluded | the target |
| cancelled | excluded | outcome known only after the order finishes |
| refund_issued | excluded | recorded after the outcome; leaks cancellation |
| prep_time_min | excluded | measured kitchen time is only known once cooking ends; restaurants.avg_prep_min is used instead |
| rider_load | kept | assumption: dispatch knows the assigned or candidate rider's queue when the estimate is shown |
| order_ts | replaced | used only through hour, peak flag and cyclical encoding |
| is_value_outlier | excluded | audit flag added in Part A, not a raw order column |

Linear design matrix (with intercept) rank **31** of **31** columns: full column rank.

## 3. Linear and k-nearest-neighbour models

| feature | coef_model_units | per_original_unit |
|---|---|---|
| weather_heavy_rain | 14.0376 | 14.0376 |
| distance_km | 11.2535 | 4.1504 |
| weather_rain | 5.9786 | 5.9786 |

`per_original_unit` divides a scaled coefficient by the feature's standard deviation, giving minutes per unit (per km for distance). A dummy coefficient is the difference in minutes from the dropped category. Dropped categories: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}. Distance also enters through `distance_x_rain` and the bands, so its main coefficient is the effect in dry weather within a band.

Reading the three: `weather_heavy_rain` adds 14.0 minutes compared with `clear` weather; each extra unit of `distance_km` adds 4.2 minutes; `weather_rain` adds 6.0 minutes compared with `clear` weather (other features held fixed).

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.3106 | 0.2439 |
| 5 | 7.8311 | 0.2528 |
| 7 | 7.6617 | 0.2516 |
| 9 | 7.5709 | 0.2577 |
| 11 | 7.5325 | 0.2868 |
| 13 | 7.5282 | 0.2723 |
| 15 | 7.5286 | 0.2653 |
| 17 | 7.5284 | 0.268 |
| 19 | 7.542 | 0.272 |
| 21 | 7.556 | 0.2692 |
| 23 | 7.5732 | 0.2641 |
| 25 | 7.5851 | 0.2591 |
| 27 | 7.6123 | 0.2519 |
| 29 | 7.6338 | 0.2492 |
| 31 | 7.6505 | 0.2488 |

Chosen k = **13**.

## 4. Regularisation

| model | best_params | cv_rmse | zero_coefficients |
|---|---|---|---|
| ridge | {"alpha": 1.0} | 5.4198 | 0 |
| lasso | {"alpha": 0.01} | 5.4154 | 12 |
| elasticnet | {"alpha": 0.0031622776601683794, "l1_ratio": 0.8} | 5.4183 | 3 |

Lasso sets 12 coefficients to exactly zero: items, rating, hour, hour_sin, restaurant_freq, city_Delhi, city_Mumbai, city_Pune, payment_mode_cod, payment_mode_wallet, cuisine_Pizza, distance_band_short. A zeroed dummy means no different from its baseline category. The L1 penalty has a corner at zero, so the optimum can sit exactly there; Ridge's squared penalty is smooth, its pull fades as a coefficient approaches zero, and it only shrinks.

## 5. Tree ensembles

Random forest (80% part): out-of-bag R2 **0.8361**, validation R2 **0.8341** (test R2 0.8302, reporting only). XGBoost early stopping on the same split: best iteration **361**, validation RMSE 5.498.

| rank | impurity_feature | impurity | permutation_feature | rmse_increase |
|---|---|---|---|---|
| 1 | distance_km | 0.694 | distance_km | 9.84 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 2.8491 |
| 3 | distance_x_rain | 0.0581 | distance_x_rain | 1.4031 |
| 4 | rider_load | 0.0276 | is_peak | 0.6996 |
| 5 | is_peak | 0.0245 | rider_load | 0.6737 |

The two rankings can disagree because impurity importance is measured on training splits and favours features with many distinct values, whereas permutation importance measures the loss of accuracy on unseen rows and shares credit between correlated features.

## 6. Protocol and tracking
5-fold CV (shuffle, seed 42) on the training set selects; one 80/20 validation split gives `val_rmse`; the test set scores only the final model. Grid search: random forest. Randomised search: 20 XGBoost configurations. 34 runs are in `experiments/experiment_log.csv`. Chosen: **lasso {"alpha": 0.01}** (CV RMSE 5.415).

## 7. Test results and segments

FINAL: test RMSE **5.578**, MAE **4.144**, R2 **0.857**. Reduction against baseline: **62.2%** (meets the 30% target). Residual mean 0.007, standard deviation 5.579.

| segment | n | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.2851 | 0.0117 | 5.2902 |
| Delhi | 450 | 5.4793 | 0.1564 | 5.4832 |
| Hyderabad | 426 | 5.4238 | -0.0628 | 5.4299 |
| Mumbai | 525 | 5.4268 | 0.1918 | 5.4286 |
| Pune | 473 | 6.2472 | -0.2843 | 6.2473 |

| segment | n | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| short | 950 | 4.3469 | -0.035 | 4.3491 |
| medium | 866 | 4.9454 | -0.0734 | 4.9477 |
| long | 485 | 5.9243 | -0.0655 | 5.93 |
| distance missing | 91 | 14.173 | 1.5872 | 14.1619 |

Bands: short <= 3 km, medium 3-6 km, long > 6 km. Residual spread by band: 4.35, 4.95, 5.93 min, so errors widen with distance: a long trip should be shown as a range, wider than for a short one.

In business terms, a typical estimate is off by about 4 minutes. Limitations: the data is synthetic and covers four months, and the model cannot see live traffic or kitchen delays. It is least reliable for the `distance missing` segment (RMSE 14.17 min).

When distance is missing the pipeline substitutes the median for the strongest predictor, so those estimates are much weaker. A product should recompute distance before quoting a time, or show a wide range.

## 8. Artefact

`models/eta_pipeline.joblib`, 0.003 MB, SHA-256 `7998ba9d7aedf87187965429a337cf13cdec16d8a291df19385740a9410c599b`. A joblib file can execute code on load, so never load one from an untrusted source.
