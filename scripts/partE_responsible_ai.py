"""Part E: drift, fairness, privacy, oversight, model cards, decisions and the Part E report."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops import drift
from src.costs import cost_per_1000, sweep_thresholds
from src.features import BAND_EDGES, BAND_LABELS, CATEGORICAL, NUMERIC
from src.report import md_table, write

SEED = 42
CALL_COST = 40  # assumption: a human support call costs more than the INR 15 confirmation
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta = joblib.load("models/eta_pipeline.joblib")
cancel = joblib.load("models/cancel_pipeline.joblib")
cfg = json.load(open("models/cancel_threshold.json"))
t_low = cfg["threshold"]
y = test.cancelled.to_numpy()
prob = cancel.predict_proba(test)[:, 1]
flag = (prob >= t_low).astype(int)

# ---- drift ----
features = NUMERIC + CATEGORICAL
same = drift.report(train, test, features)
shifted = drift.report(train, drift.shifted_copy(test), features)
assert shifted.set_index("feature").psi["distance_km"] > 0.2 and (same.psi <= 0.2).all()
print(same.to_string(index=False)); print(shifted.to_string(index=False))

# ---- fairness ----
rows = []
for city in sorted(test.city.unique()):
    m = (test.city == city).to_numpy()
    tp, fp = int((flag[m] & y[m]).sum()), int((flag[m] & (1 - y[m])).sum())
    rows.append({"city": city, "orders": int(m.sum()), "positives": int(y[m].sum()),
                 "selection_rate": flag[m].mean(), "tpr": tp / y[m].sum(), "fpr": fp / (1 - y[m]).sum(),
                 "precision": tp / max(tp + fp, 1)})
fair = pd.DataFrame(rows)
dp = fair.selection_rate.max() - fair.selection_rate.min()
eo = fair.tpr.max() - fair.tpr.min()
ratio = fair.selection_rate.min() / fair.selection_rate.max()
print(fair.to_string(index=False)); print(f"DP diff {dp:.4f}; EO diff {eo:.4f}; selection ratio {ratio:.3f}")

# ---- oversight bands (both thresholds from out-of-fold cost sweeps on training data) ----
oof = cross_val_predict(clone(cancel), train, train.cancelled,
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
high_sweep = sweep_thresholds(train.cancelled, oof, cost_fp=CALL_COST)
t_high = float(high_sweep.threshold[high_sweep.cost.idxmin()])
assert t_high > t_low
bands = []
for name, lo, hi, action, fp_cost in [
        (f"low (< {t_low})", 0, t_low, "no action", 0),
        (f"medium ({t_low} to < {t_high})", t_low, t_high, "proactive confirmation message", 15),
        (f"high (>= {t_high})", t_high, 1.01, "human support call", CALL_COST)]:
    m = (prob >= lo) & (prob < hi)
    per = 1000 / len(y)
    cancels, others = y[m].sum() * per, (1 - y[m]).sum() * per
    bands.append({"band": name, "action": action, "orders_per_1000": m.sum() * per,
                  "cancellations_per_1000": cancels,
                  "cost_inr_per_1000": cancels * 120 if fp_cost == 0 else others * fp_cost})
bands = pd.DataFrame(bands)
never = cost_per_1000(y, np.zeros_like(y))
print(bands.to_string(index=False)); print("never-flag cost", round(never), "t_high", t_high)

# ---- privacy ----
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
privacy = []


def add(file, spec):
    for col, cls, decision in spec:
        privacy.append({"file": file, "column": col, "class": cls, "decision_and_reason": decision})


add("orders.csv", [("order_id", D, "do not log; links to one person's order"), ("customer_id", D, "do not log; identifies the account"),
    ("restaurant_id", N, "business entity; model input only"), ("order_ts", Q, "exact time can single out an order; coarsen for analytics"),
    ("city", Q, "keep coarse; used for fairness"), ("items", Q, "unusual baskets are recognisable"), ("order_value_inr", Q, "unusual values are recognisable"),
    ("distance_km", Q, "hints at home location"), ("prep_time_min", N, "kitchen operation"), ("rider_load", N, "operational"),
    ("weather", N, "environmental"), ("payment_mode", Q, "financial behaviour"), ("promo_used", Q, "behavioural"),
    ("delivery_time_min", N, "operational outcome"), ("cancelled", Q, "behavioural outcome"), ("refund_issued", Q, "financial outcome")])
add("restaurants.csv", [(c, N, "describes a business") for c in pd.read_csv("data/restaurants.csv").columns])
add("customers.csv", [("customer_id", D, "restrict access; pseudonymise before analysis"), ("city", Q, "coarse location"),
    ("monthly_orders", Q, "behaviour"), ("avg_order_value_inr", Q, "spending"), ("promo_share", Q, "behaviour"), ("late_night_share", Q, "routine; sensitive")])
add("interactions.csv", [("user_id", D, "pseudonymise; taste history is linkable"), ("restaurant_id", Q, "set of rated places can re-identify"),
    ("rating", Q, "preference")])
add("tickets.csv", [("ticket_id", D, "links to a support case"), ("text", Q, "free text may contain personal data; never log"), ("category", N, "label")])
add("anomaly_truth.csv", [("order_id", D, "points to a specific order")])
add("help_center.json", [("doc_id", N, "policy code"), ("text", N, "published policy")])
add("golden_set.json", [("question", N, "written test question"), ("expected_doc_id", N, "label")])
privacy = pd.DataFrame(privacy)
for f, col in [(f, None) for f in ["orders", "restaurants", "customers", "interactions", "tickets", "anomaly_truth"]]:
    have = set(pd.read_csv(f"data/{f}.csv", nrows=1).columns)
    assert have == set(privacy[privacy.file == f"{f}.csv"].column), f

# ---- model cards ----
target = "delivery_time_min"
pred = eta.predict(test)
rmse = root_mean_squared_error(test[target], pred)
band = pd.cut(test.distance_km, BAND_EDGES, labels=BAND_LABELS)
eta_seg = []
for label, m in [*[(c, test.city == c) for c in sorted(test.city.unique())],
                 *[(f"distance {b}", band == b) for b in BAND_LABELS], ("distance missing", test.distance_km.isna())]:
    m = np.asarray(m)
    eta_seg.append({"segment": label, "n": int(m.sum()), "rmse": root_mean_squared_error(test[target][m], pred[m])})
write("docs/model_card_eta.md", [
    "# Model card - delivery-time (ETA) model",
    "## Intended use\nShow customers an estimated delivery time at order placement. Not for rider performance evaluation or pay.",
    f"## Training data\n{len(train)} synthetic orders, January to April 2026, five cities (`data/train.csv`). Model: {type(eta['model']).__name__}.",
    f"## Metrics (test, {len(test)} orders)\nRMSE {rmse:.3f} min, MAE {mean_absolute_error(test[target], pred):.3f} min, R2 {r2_score(test[target], pred):.3f}.",
    md_table(pd.DataFrame(eta_seg)),
    "## Limitations\nSynthetic data; no traffic, festival or kitchen-queue signal; weak when distance is missing; errors grow on long trips.",
    "## Ethical considerations\nDo not penalise riders for missing an estimate, and do not let the estimate encourage unsafe riding. Show a range on long or bad-weather trips.",
])
write("docs/model_card_cancel_risk.md", [
    "# Model card - cancellation-risk classifier",
    "## Intended use\nRank orders for a proactive confirmation. Not for refusing orders, blocking payment methods or changing prices.",
    f"## Training data\n{len(train)} synthetic orders with {int(train.cancelled.sum())} cancellations. Model: {type(cancel['model']).__name__}, threshold {t_low}.",
    f"## Metrics (test)\nPR-AUC {average_precision_score(y, prob):.3f} (no-skill {y.mean():.3f}); cost INR {cost_per_1000(y, flag):.0f} per 1,000 orders against {never:.0f} with no flags.",
    md_table(fair),
    "## Limitations\nAbout four in five flags are orders that would have completed. Scores are not calibrated probabilities (positive-class weighting). Few positives per city, so city figures are noisy.",
    "## Ethical considerations\nCash-on-delivery users are flagged more often; keep the action helpful (a confirmation), never punitive, and review city and payment-mode rates monthly.",
])
write("docs/decisions.md", [
    "# Decision records",
    "## DR1 - Exclude prep_time_min\n- Context: measured kitchen time is not known when the estimate is shown.\n- Decision: use the restaurant's `avg_prep_min`.\n- Consequence: slightly higher error, but offline results can be reproduced in serving.",
    "## DR2 - Keep rider_load\n- Context: depends on dispatch having a candidate rider at order time.\n- Decision: keep, as a stated assumption.\n- Consequence: if dispatch cannot supply it, both models must be retrained without it.",
    f"## DR3 - Cost-based threshold\n- Context: a missed cancellation costs INR 120, a false flag INR 15.\n- Decision: threshold {t_low} from out-of-fold training predictions, stored in `models/cancel_threshold.json`.\n- Consequence: it must be re-derived whenever the model or costs change.",
    "## DR4 - Offline stand-ins for language models\n- Context: the build machine could not download Hugging Face models.\n- Decision: keyword triage, TF-IDF retrieval, extractive answers, overlap judge.\n- Consequence: assistant quality is limited and triage does not generalise; `USE_HF=1` switches backends, which must be evaluated before use.",
    "## Risk register\n\n| risk | likelihood | impact | mitigation |\n|---|---|---|---|\n| Data drift (weather, longer trips) | medium | high | weekly PSI check and retraining rule |\n| Wrong policy returned to a customer | high with stand-ins | high | show source id, evaluate a semantic model, human escalation |\n| Prompt injection | medium | medium | two-level guard, fail-closed answers |\n| Uneven flag rates by city or payment mode | medium | medium | monthly fairness review |\n| Malicious model file | low | high | load only repository-built files, record hashes |",
])

# ---- Part E report ----
write("reports/partE_serving_and_responsible_ai.md", [
    "# Part E - Serving, MLOps and responsible AI",
    "## 1. API\n`app/main.py` serves `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`. Both pipelines embed "
    "`build_features` and the training frequency counts, so serving runs the same transformation code as training. `tests/api_checks.py` shows equality to 1e-9 "
    "(output in `docs/verification_log.md`).",
    "## 2. Packaging\nPinned `requirements.txt`, slim-Python `Dockerfile` that installs requirements before copying code, `.dockerignore`, `.gitignore`.",
    "## 3. Release gates\n`mlops/pipeline_gates.py` runs data, model and output gates and exits non-zero on failure. The 5% minority-share limit is "
    "configurable (`--min-minority-share`) because a naturally rare event can sit below it without the data being wrong.",
    "## 4. Logging and monitoring\nOne JSON line per prediction with timestamp, model version, endpoint, prediction, confidence and latency; no request body or identifier. "
    "For ETA, confidence is the share of validation orders in the same distance band predicted within 10 minutes; for cancel risk, the score of the predicted class "
    "(uncalibrated); for support, the top similarity. Counter, gauge and latency distribution are in `mlops/monitoring.py` (in-process, reset on restart). "
    "Latency figures are in the verification log. P99 matters more than the average because it is what the slowest 1 in 100 customers wait, and an average hides it.",
    "## 5. Drift", "### (a) Training versus test", md_table(same), "### (b) Training versus shifted test (distance +4 km, heavy rain 25%)", md_table(shifted),
    "PSI: below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant. `promo_used` has one bin, so its PSI is 0 by construction.",
    "**Retraining rule:** run these checks weekly; retrain when any model input has PSI above 0.2 for two consecutive weeks, or at once if the live ETA RMSE or "
    "cancel-risk cost worsens by more than 10% on labelled orders. A candidate replaces the live model only after passing all release gates.",
    "## 6. Fairness (test, chosen threshold)", md_table(fair),
    f"Demographic parity difference **{dp:.4f}**, equal-opportunity difference **{eo:.4f}**, selection ratio **{ratio:.3f}** "
    f"({'flagged, below 0.80' if ratio < 0.8 else 'not flagged, at or above 0.80'}). "
    f"Each city has only {fair.positives.min()} to {fair.positives.max()} cancellations, so one order moves a true-positive rate by several points; "
    "these gaps are not solid evidence of bias. Mitigation: monitor over a longer window and, if a gap persists, set per-city thresholds; the trade-off is "
    "more complexity, possibly higher total cost, and treating identical orders differently by location.",
    "## 7. Privacy", md_table(privacy),
    "`train.csv`, `test.csv` and their imputed copies hold the `orders.csv` columns plus `is_value_outlier` (quasi-identifier). `oos_questions.json` (question, type) is non-identifying.",
    "Pseudonymisation replaces an identifier with a token that can be linked back using a separately held key. Anonymisation removes the link so a person cannot reasonably be re-identified.",
    "**Decision:** prediction logs store no identifiers at all. Monitoring needs only versions, outputs and latency; if debugging later needs linkage, add a keyed hash with a rotating secret held outside the repository.",
    "## 8. Documentation\n`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`.",
    "## 9. Human oversight", md_table(bands),
    f"Lower threshold: the Stage 2 cost sweep (false positive INR 15). Upper threshold: the same sweep with an assumed INR {CALL_COST} human call. "
    "Cost is missed cancellations x 120 in the low band and unnecessary messages or calls in the others, assuming an action prevents the INR 120 waste. "
    f"Total INR {bands.cost_inr_per_1000.sum():.0f} per 1,000 orders against {never:.0f} with no action.",
])
