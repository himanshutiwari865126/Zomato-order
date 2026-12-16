# Part E - Serving, MLOps and responsible AI

## 1. API
`app/main.py` serves `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`. Both pipelines embed `build_features` and the training frequency counts, so serving runs the same transformation code as training. `tests/api_checks.py` shows equality to 1e-9 (output in `docs/verification_log.md`).

## 2. Packaging
Pinned `requirements.txt`, slim-Python `Dockerfile` that installs requirements before copying code, `.dockerignore`, `.gitignore`.

## 3. Release gates
`mlops/pipeline_gates.py` runs data, model and output gates and exits non-zero on failure. The 5% minority-share limit is configurable (`--min-minority-share`) because a naturally rare event can sit below it without the data being wrong.

## 4. Logging and monitoring
One JSON line per prediction with timestamp, model version, endpoint, prediction, confidence and latency; no request body or identifier. For ETA, confidence is the share of validation orders in the same distance band predicted within 10 minutes; for cancel risk, the score of the predicted class (uncalibrated); for support, the top similarity. Counter, gauge and latency distribution are in `mlops/monitoring.py` (in-process, reset on restart). Latency figures are in the verification log. P99 matters more than the average because it is what the slowest 1 in 100 customers wait, and an average hides it.

## 5. Drift

### (a) Training versus test

| feature | model_feature | ks_stat | ks_p | psi | bins | flag |
|---|---|---|---|---|---|---|
| items | yes | 0.008 | 1 | 0.0009 | 6 | no drift |
| order_value_inr | yes | 0.0133 | 0.886 | 0.0018 | 10 | no drift |
| distance_km | yes | 0.0142 | 0.847 | 0.0025 | 10 | no drift |
| prep_time_min | not a model feature | 0.0144 | 0.832 | 0.0025 | 10 | no drift |
| rider_load | yes | 0.0048 | 1 | 0.0007 | 5 | no drift |
| promo_used | yes | 0.008 | 1 | 0 | 1 | no drift |
| weather | yes |  |  | 0.0007 | 4 | no drift |

### (b) Training versus shifted test (distance +4 km, heavy rain 25%)

| feature | model_feature | ks_stat | ks_p | psi | bins | flag |
|---|---|---|---|---|---|---|
| items | yes | 0.008 | 1 | 0.0009 | 6 | no drift |
| order_value_inr | yes | 0.0133 | 0.886 | 0.0018 | 10 | no drift |
| distance_km | yes | 0.6178 | 3.41e-321 | 4.9036 | 10 | significant drift |
| prep_time_min | not a model feature | 0.0144 | 0.832 | 0.0025 | 10 | no drift |
| rider_load | yes | 0.0048 | 1 | 0.0007 | 5 | no drift |
| promo_used | yes | 0.008 | 1 | 0 | 1 | no drift |
| weather | yes |  |  | 0.2326 | 4 | significant drift |

PSI: below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant. `promo_used` has one bin, so its PSI is 0 by construction.

**Retraining rule:** run these checks weekly; retrain when any model input has PSI above 0.2 for two consecutive weeks, or at once if the live ETA RMSE or cancel-risk cost worsens by more than 10% on labelled orders. A candidate replaces the live model only after passing all release gates.

## 6. Fairness (test, chosen threshold)

| city | orders | positives | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.168 | 0.4545 | 0.1485 | 0.1724 |
| Delhi | 450 | 25 | 0.1533 | 0.6 | 0.1271 | 0.2174 |
| Hyderabad | 426 | 29 | 0.1643 | 0.5862 | 0.1335 | 0.2429 |
| Mumbai | 525 | 29 | 0.1867 | 0.6552 | 0.1593 | 0.1939 |
| Pune | 473 | 41 | 0.1607 | 0.5122 | 0.1273 | 0.2763 |

Demographic parity difference **0.0333**, equal-opportunity difference **0.2006**, selection ratio **0.821** (not flagged, at or above 0.80). Each city has only 25 to 41 cancellations, so one order moves a true-positive rate by several points; these gaps are not solid evidence of bias. Mitigation: monitor over a longer window and, if a gap persists, set per-city thresholds; the trade-off is more complexity, possibly higher total cost, and treating identical orders differently by location.

## 7. Privacy

| file | column | class | decision_and_reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | do not log; links to one person's order |
| orders.csv | customer_id | direct identifier | do not log; identifies the account |
| orders.csv | restaurant_id | non-identifying | business entity; model input only |
| orders.csv | order_ts | quasi-identifier | exact time can single out an order; coarsen for analytics |
| orders.csv | city | quasi-identifier | keep coarse; used for fairness |
| orders.csv | items | quasi-identifier | unusual baskets are recognisable |
| orders.csv | order_value_inr | quasi-identifier | unusual values are recognisable |
| orders.csv | distance_km | quasi-identifier | hints at home location |
| orders.csv | prep_time_min | non-identifying | kitchen operation |
| orders.csv | rider_load | non-identifying | operational |
| orders.csv | weather | non-identifying | environmental |
| orders.csv | payment_mode | quasi-identifier | financial behaviour |
| orders.csv | promo_used | quasi-identifier | behavioural |
| orders.csv | delivery_time_min | non-identifying | operational outcome |
| orders.csv | cancelled | quasi-identifier | behavioural outcome |
| orders.csv | refund_issued | quasi-identifier | financial outcome |
| restaurants.csv | restaurant_id | non-identifying | describes a business |
| restaurants.csv | cuisine | non-identifying | describes a business |
| restaurants.csv | rating | non-identifying | describes a business |
| restaurants.csv | avg_prep_min | non-identifying | describes a business |
| restaurants.csv | price_tier | non-identifying | describes a business |
| customers.csv | customer_id | direct identifier | restrict access; pseudonymise before analysis |
| customers.csv | city | quasi-identifier | coarse location |
| customers.csv | monthly_orders | quasi-identifier | behaviour |
| customers.csv | avg_order_value_inr | quasi-identifier | spending |
| customers.csv | promo_share | quasi-identifier | behaviour |
| customers.csv | late_night_share | quasi-identifier | routine; sensitive |
| interactions.csv | user_id | direct identifier | pseudonymise; taste history is linkable |
| interactions.csv | restaurant_id | quasi-identifier | set of rated places can re-identify |
| interactions.csv | rating | quasi-identifier | preference |
| tickets.csv | ticket_id | direct identifier | links to a support case |
| tickets.csv | text | quasi-identifier | free text may contain personal data; never log |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | points to a specific order |
| help_center.json | doc_id | non-identifying | policy code |
| help_center.json | text | non-identifying | published policy |
| golden_set.json | question | non-identifying | written test question |
| golden_set.json | expected_doc_id | non-identifying | label |

`train.csv`, `test.csv` and their imputed copies hold the `orders.csv` columns plus `is_value_outlier` (quasi-identifier). `oos_questions.json` (question, type) is non-identifying.

Pseudonymisation replaces an identifier with a token that can be linked back using a separately held key. Anonymisation removes the link so a person cannot reasonably be re-identified.

**Decision:** prediction logs store no identifiers at all. Monitoring needs only versions, outputs and latency; if debugging later needs linkage, add a keyed hash with a rotating secret held outside the repository.

## 8. Documentation
`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`.

## 9. Human oversight

| band | action | orders_per_1000 | cancellations_per_1000 | cost_inr_per_1000 |
|---|---|---|---|---|
| low (< 0.6) | no action | 832.776 | 29.2642 | 3511.71 |
| medium (0.6 to < 0.78) | proactive confirmation message | 120.819 | 16.7224 | 1561.45 |
| high (>= 0.78) | human support call | 46.4047 | 19.6488 | 1070.23 |

Lower threshold: the Stage 2 cost sweep (false positive INR 15). Upper threshold: the same sweep with an assumed INR 40 human call. Cost is missed cancellations x 120 in the low band and unnecessary messages or calls in the others, assuming an action prevents the INR 120 waste. Total INR 6143 per 1,000 orders against 7876 with no action.
