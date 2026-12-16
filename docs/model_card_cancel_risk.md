# Model card - cancellation-risk classifier

## Intended use
Rank orders for a proactive confirmation. Not for refusing orders, blocking payment methods or changing prices.

## Training data
9568 synthetic orders with 626 cancellations. Model: XGBClassifier, threshold 0.6.

## Metrics (test)
PR-AUC 0.343 (no-skill 0.066); cost INR 5474 per 1,000 orders against 7876 with no flags.

| city | orders | positives | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.168 | 0.4545 | 0.1485 | 0.1724 |
| Delhi | 450 | 25 | 0.1533 | 0.6 | 0.1271 | 0.2174 |
| Hyderabad | 426 | 29 | 0.1643 | 0.5862 | 0.1335 | 0.2429 |
| Mumbai | 525 | 29 | 0.1867 | 0.6552 | 0.1593 | 0.1939 |
| Pune | 473 | 41 | 0.1607 | 0.5122 | 0.1273 | 0.2763 |

## Limitations
About four in five flags are orders that would have completed. Scores are not calibrated probabilities (positive-class weighting). Few positives per city, so city figures are noisy.

## Ethical considerations
Cash-on-delivery users are flagged more often; keep the action helpful (a confirmation), never punitive, and review city and payment-mode rates monthly.
