# Model card - delivery-time (ETA) model

## Intended use
Show customers an estimated delivery time at order placement. Not for rider performance evaluation or pay.

## Training data
9568 synthetic orders, January to April 2026, five cities (`data/train.csv`). Model: Lasso.

## Metrics (test, 2392 orders)
RMSE 5.578 min, MAE 4.144 min, R2 0.857.

| segment | n | rmse |
|---|---|---|
| Bengaluru | 518 | 5.2851 |
| Delhi | 450 | 5.4793 |
| Hyderabad | 426 | 5.4238 |
| Mumbai | 525 | 5.4268 |
| Pune | 473 | 6.2472 |
| distance short | 950 | 4.3469 |
| distance medium | 866 | 4.9454 |
| distance long | 485 | 5.9243 |
| distance missing | 91 | 14.173 |

## Limitations
Synthetic data; no traffic, festival or kitchen-queue signal; weak when distance is missing; errors grow on long trips.

## Ethical considerations
Do not penalise riders for missing an estimate, and do not let the estimate encourage unsafe riding. Show a range on long or bad-weather trips.
