# Zomato Order Intelligence Platform (capstone)

One system for delivery-time estimates, cancellation risk, customer intelligence and a support assistant. The scenario is fictional and all data is synthetic.

## Layout

| path | content |
|---|---|
| `data/` | generator, generated data, train/test splits, out-of-scope questions |
| `src/` | cleaning, shared features, costs, recommender, report helpers |
| `scripts/` | one or more runnable scripts per Part |
| `app/`, `guardrails/`, `mlops/`, `tests/` | API and assistant, guards, gates/monitoring/drift, API checks |
| `models/`, `experiments/`, `prompts/` | saved models, run log and manual grades, prompt templates |
| `reports/`, `docs/` | Part reports, model cards, decisions, verification log |

## Setup

Python 3.12. `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt` (macOS also needs `brew install libomp`).

The recorded runs used the pinned versions on Linux, Python 3.12, with a CPU build of torch 2.13.0 from conda-forge. Installing from `requirements.txt` in a new environment has **not** been verified yet.

## Free-path choices

- **Language model:** deterministic stand-ins (keyword triage, verbatim top policy, overlap judge, heuristic injection check), because the build machine could not reach the Hugging Face hub.
- **Embeddings:** TF-IDF with cosine similarity as the dense stand-in.
- **Re-ranker:** none, so the `reranked` column equals `hybrid`.
- **Optional real models:** `pip install transformers sentence-transformers` and set `USE_HF=1`. This path is written but has **not been run**.
- **Docker:** not available on the build machine; the `Dockerfile` has not been built.

## Reproduce (from the repository root, in this order)

| command | result it prints |
|---|---|
| `python data/generate_data.py` | 12,400 rows, 12,000 unique orders, cancel rate 0.0653 |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaned rows 11,960 |
| `PYTHONPATH=. python scripts/partB_eta.py` | lasso, test RMSE 5.578, 62.2% below baseline |
| `PYTHONPATH=. python scripts/partB_cancel.py` | XGBoost, threshold 0.6, test PR-AUC 0.343 |
| `PYTHONPATH=. python scripts/partB_neural.py` | network PR-AUC 0.290, keep the tree model |
| `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | K=3, item-based RMSE 1.006 against 1.175 |
| `PYTHONPATH=. python scripts/partD_build_index.py` | 18 documents indexed |
| `PYTHONPATH=. python scripts/partD_evaluate.py` | hybrid MRR 0.685, threshold 0.25 |
| `PYTHONPATH=. python scripts/partE_responsible_ai.py` | drift, fairness and oversight tables |
| `PYTHONPATH=. python tests/api_checks.py` | ALL API CHECKS PASSED |
| `PYTHONPATH=. python scripts/partE_simulate.py` | 200 requests, P50/P95/P99 latency |
| `PYTHONPATH=. python mlops/pipeline_gates.py` | RELEASE OK |
| `PYTHONPATH=. python scripts/partE_make_bad_data.py` then `PYTHONPATH=. python mlops/pipeline_gates.py --data logs/train_bad.csv` | RELEASE BLOCKED, exit status 1 |

## Run the API

`PYTHONPATH=. python scripts/partD_build_index.py`, then `PYTHONPATH=. uvicorn app.main:app --port 8000`.

`POST /predict/eta` and `/predict/cancel-risk` take `restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used`. `POST /support/ask` takes `question`. Load only model files built by this repository.

## Data dictionary: `data/orders.csv` (raw, deliberately dirty)

| column | meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to `customers.csv` |
| restaurant_id | joins to `restaurants.csv` |
| order_ts | order time as text, in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` |
| city | city, with inconsistent case, stray spaces and "Bangalore" |
| items | number of items |
| order_value_inr | basket value in INR; some rows are text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0/1 |
| delivery_time_min | target of the ETA model |
| cancelled | 0/1, target of the cancellation model |
| refund_issued | 0/1, recorded after the outcome |

## Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share.
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); user_id is not customer_id.
- `tickets.csv`: ticket_id, text, category.
- `help_center.json`: 18 policies (doc_id, text). `golden_set.json`: 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal orders, used only for scoring.
- `train.csv`, `test.csv` (missing values kept) and `*_imputed.csv`: Part A splits with `is_value_outlier`.
- `oos_questions.json`: 8 out-of-scope questions (near and far domain).
