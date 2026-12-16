"""Part B Stage 2: cancellation-risk classifier."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.costs import cost_per_1000, sweep_thresholds
from src.features import freq_counts_from, make_pipeline, make_steps
from src.report import md_table, write

SEED = 42
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y, yt = train.cancelled, test.cancelled
freq = freq_counts_from(train)
folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
counts = pd.DataFrame({"set": ["train", "test"], "completed": [(y == 0).sum(), (yt == 0).sum()],
                       "cancelled": [y.sum(), yt.sum()], "positive_rate": [y.mean(), yt.mean()]})
dummy_acc = float((yt == 0).mean())
no_skill = float(yt.mean())
print(f"dummy accuracy {dummy_acc:.4f}; no-skill PR-AUC {no_skill:.4f}")

# ---- leakage demonstration ----
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.features import build_features, make_preprocessor, NUMERIC, CATEGORICAL


def leaky_features(df):
    out = build_features(df, freq)
    out["refund_issued"] = df["refund_issued"].to_numpy()
    out["delivery_time_min"] = df["delivery_time_min"].to_numpy()
    return out


pre = make_preprocessor(True)
pre = ColumnTransformer(pre.transformers + [("leak", StandardScaler(), ["refund_issued", "delivery_time_min"])])
leaky = Pipeline([("features", FunctionTransformer(leaky_features)), ("pre", pre),
                  ("model", LogisticRegression(max_iter=5000))]).fit(train, y)
leak_auc = roc_auc_score(yt, leaky.predict_proba(test)[:, 1])
print(f"leaky ROC-AUC {leak_auc:.4f}")


def logreg(**kw):
    return make_pipeline(LogisticRegression(max_iter=5000, **kw), freq, True)


def prf(pred):
    return {"precision": precision_score(yt, pred, zero_division=0),
            "recall": recall_score(yt, pred), "f1": f1_score(yt, pred, zero_division=0)}


# ---- logistic regression, default and weighted ----
plain = logreg().fit(train, y)
weighted = logreg(class_weight="balanced").fit(train, y)
lr_rows, five = [], None
for label, m in [("default", plain), ("class_weight=balanced", weighted)]:
    pred = m.predict(test)
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn)
    f = 2 * p * r / (p + r) if p + r else 0.0
    lib = prf(pred)
    assert np.allclose([p, r, f], [lib["precision"], lib["recall"], lib["f1"]])
    print(f"{label}: hand P/R/F1 {p:.4f} {r:.4f} {f:.4f} == library OK")
    lr_rows.append({"model": label, "TN": tn, "FP": fp, "FN": fn, "TP": tp, **lib})
five = pd.DataFrame({"order_id": test.order_id.head(5), "predicted_class": plain.predict(test.head()),
                     "predicted_probability": plain.predict_proba(test.head())[:, 1]})

# ---- five approaches ----
spw = float((y == 0).sum() / (y == 1).sum())
approaches = {
    "a_logreg": logreg(),
    "b_logreg_weighted": logreg(class_weight="balanced"),
    "c_logreg_smote": ImbPipeline([*make_steps(freq, True), ("smote", SMOTE(random_state=SEED)),
                                   ("model", LogisticRegression(max_iter=5000))]),
    "d_random_forest_weighted": make_pipeline(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, class_weight="balanced", random_state=SEED), freq, False),
    "e_xgboost_weighted": make_pipeline(XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, scale_pos_weight=spw,
        random_state=SEED, n_jobs=1), freq, False),
}
scoring = ["precision", "recall", "f1", "average_precision", "roc_auc"]
cv_rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y, cv=folds, scoring=scoring)
    cv_rows.append({"approach": name, **{s: r[f"test_{s}"].mean() for s in scoring},
                    "ap_fold_std": r["test_average_precision"].std()})
cv_table = pd.DataFrame(cv_rows).rename(columns={"average_precision": "pr_auc"})
print(cv_table.to_string(index=False))
ranked = cv_table.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best = ranked.approach[0]
gap = ranked.pr_auc[0] - ranked.pr_auc[1]
near_tie = gap < ranked.ap_fold_std[0]
print("best:", best, "gap to second", round(gap, 4), "near tie", near_tie)

# ---- decision tree and pruning ----
full = make_pipeline(DecisionTreeClassifier(random_state=SEED), freq, False).fit(train, y)
search = GridSearchCV(make_pipeline(DecisionTreeClassifier(random_state=SEED), freq, False),
                      {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [25, 50, 100, 200]},
                      cv=folds, scoring="average_precision").fit(train, y)
pruned = search.best_estimator_
tree_rows = []
for label, m in [("unpruned", full), ("pruned", pruned)]:
    a = average_precision_score(y, m.predict_proba(train)[:, 1])
    b = average_precision_score(yt, m.predict_proba(test)[:, 1])
    tree_rows.append({"tree": label, "depth": m["model"].get_depth(), "leaves": m["model"].get_n_leaves(),
                      "train_pr_auc": a, "test_pr_auc": b, "gap": a - b})
share = np.bincount(y) / len(y)
gini = 1 - np.sum(share ** 2)
assert abs(gini - full["model"].tree_.impurity[0]) < 1e-9
print(f"root gini hand {gini:.10f} library {full['model'].tree_.impurity[0]:.10f}")
rules = export_text(pruned["model"], feature_names=[n.split("__", 1)[1] for n in pruned["pre"].get_feature_names_out()])

# ---- threshold by cost, out-of-fold training predictions only ----
chosen = approaches[best]
oof = cross_val_predict(chosen, train, y, cv=folds, method="predict_proba")[:, 1]
sweep = sweep_thresholds(y, oof)
threshold = float(sweep.loc[sweep.cost.idxmin(), "threshold"])
final = chosen.fit(train, y)
p_test = final.predict_proba(test)[:, 1]
cost_rows = []
for label, t in [("chosen", threshold), ("default 0.5", 0.5)]:
    pred = (p_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    cost_rows.append({"threshold_rule": label, "threshold": t, "cost_inr_per_1000": cost_per_1000(yt, pred),
                      "recall": recall_score(yt, pred), "precision": precision_score(yt, pred, zero_division=0),
                      "TN": tn, "FP": fp, "FN": fn, "TP": tp})
cost_table = pd.DataFrame(cost_rows)
print(cost_table.to_string(index=False))
test_ap, test_auc = average_precision_score(yt, p_test), roc_auc_score(yt, p_test)

# ---- SHAP on XGBoost ----
xgb = approaches["e_xgboost_weighted"].fit(train, y)
Xte = xgb[:-1].transform(test)
names = [n.split("__", 1)[1] for n in xgb["pre"].get_feature_names_out()]
explainer = shap.TreeExplainer(xgb["model"])
sv = explainer.shap_values(Xte)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb["model"].predict(Xte, output_margin=True)
top5 = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False).head(5)
px = xgb.predict_proba(test)[:, 1]
order = np.argsort(px)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
shap_parts = []
for label, i in picks.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4
    idx = np.argsort(-np.abs(sv[i]))[:3]
    contrib = pd.DataFrame({"feature": [names[j] for j in idx], "shap_log_odds": [float(sv[i][j]) for j in idx],
                            "model_input_value": [float(Xte[i][j]) for j in idx]})
    row = test.iloc[i]
    facts = (f"{row.distance_km} km, rider load {row.rider_load}, {row.weather} weather, pays by {row.payment_mode}, "
             f"basket INR {row.order_value_inr:.0f}, promo {'yes' if row.promo_used else 'no'}")
    plain_words = {"distance_km": "the trip distance", "rider_load": "the rider's current queue",
                   "payment_mode_cod": "whether it is cash on delivery", "order_value_inr": "the basket value",
                   "promo_used": "whether a promo was used", "rating": "the restaurant's rating",
                   "weather_heavy_rain": "whether there is heavy rain"}
    reasons = ", ".join(f"{plain_words.get(f, f)} pushes the risk {'up' if v > 0 else 'down'}"
                        for f, v in zip(contrib.feature, contrib.shap_log_odds))
    shap_parts.append(f"**{label}** (order {row.order_id}): base {base:.4f}, raw margin {margin[i]:.4f}, "
                      f"base + SHAP sum {total:.4f}.\n\n{md_table(contrib)}\n\n"
                      f"For operations: this order ({facts}) is scored as {label} mainly because {reasons}.")
    print(label, "additivity diff", abs(total - margin[i]))

joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
assert os.path.getsize("models/cancel_pipeline.joblib") < 25e6
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": threshold, "model": best, "cost_false_negative_inr": 120,
               "cost_false_positive_inr": 15, "chosen_on": "training out-of-fold predictions"}, f, indent=2)
print(f"threshold {threshold}; test PR-AUC {test_ap:.4f} ROC-AUC {test_auc:.4f}")

write("reports/partB_cancel_risk.md", [
    "# Part B Stage 2 - Cancellation-risk classifier",
    "## 1. Framing and imbalance\nPositive class: `cancelled = 1`.", md_table(counts),
    f"A dummy that never predicts a cancellation has test accuracy **{dummy_acc:.4f}** yet catches nothing. A no-skill ranking has PR-AUC **{no_skill:.4f}** (the positive rate). "
    "Accuracy rewards predicting the majority class, and ROC-AUC can look healthy because the huge number of true negatives keeps the false-positive rate small. "
    "PR-AUC looks only at how well the rare positives are found and how many flags are wrong, which is what operations pays for.",
    "## 2. Leakage audit",
    f"Logistic regression with `refund_issued` and `delivery_time_min` added: test ROC-AUC **{leak_auc:.4f}** (reporting figure). "
    "`refund_issued` is set after the outcome (every cancelled order is refunded), and `delivery_time_min` exists only once an order has been delivered. "
    "Neither exists at order time, so both are removed.",
    md_table(pd.DataFrame([("refund_issued", "excluded", "written after the outcome"),
                           ("delivery_time_min", "excluded", "known only after delivery"),
                           ("cancelled", "target", "the label"), ("order_id", "excluded", "identifier"),
                           ("customer_id", "excluded", "identifier"),
                           ("prep_time_min", "excluded", "not measured at order time (same decision as Stage 1)"),
                           ("rider_load", "kept", "assumed known from dispatch at order time (same as Stage 1)")],
                          columns=["column", "status", "reason"])),
    "## 3. Logistic regression at 0.5 (test)", md_table(pd.DataFrame(lr_rows)),
    "Class weights move the decision boundary towards catching positives: recall rises and precision falls. Hand-computed precision, recall and F1 matched the library.",
    "Class versus probability for five test orders (`predict` is the probability cut at 0.5):", md_table(five),
    "## 4. Five approaches, stratified 5-fold CV on training data", md_table(cv_table),
    "SMOTE is a step of an `imblearn` Pipeline, so it runs when a training fold is fitted and never on the validation fold or test set.",
    f"Best by mean PR-AUC: **{best}**. It leads the second ({ranked.approach[1]}) by {gap:.4f}, fold standard deviation {ranked.ap_fold_std[0]:.4f}"
    + (": a near-tie, so the order between them is not reliable; the stated criterion is applied anyway." if near_tie else "."),
    "## 5. Decision tree and pruning", md_table(pd.DataFrame(tree_rows)),
    f"The unpruned tree memorises the training data. Pruning ({search.best_params_}, chosen by CV) narrows the train-test gap. "
    f"Root Gini by hand = {gini:.6f}, equal to the library value within 1e-9.",
    "Pruned tree rules (numeric values are standardised):\n\n```\n" + rules + "```",
    "## 6. Threshold by business cost",
    f"FN costs INR 120, FP costs INR 15. Thresholds 0.05 to 0.95 (step 0.01) were swept on out-of-fold training probabilities; lowest cost at **{threshold:.2f}**.",
    md_table(sweep.iloc[::5]), md_table(cost_table),
    f"Test PR-AUC {test_ap:.4f}, ROC-AUC {test_auc:.4f}. "
    + (f"Flags from a class-weighted or resampled model are not calibrated probabilities, so the best threshold is far from the textbook 15/(15+120) = 0.11."
       if best != "a_logreg" and best in ("b_logreg_weighted", "c_logreg_smote", "d_random_forest_weighted", "e_xgboost_weighted")
       else "For a calibrated model the theoretical optimum is 15/(15+120) = 0.11, which the sweep should be close to."),
    "## 7. SHAP explanation (XGBoost)", "Global importance (mean |SHAP|, log-odds):",
    md_table(top5.rename("mean_abs_shap").rename_axis("feature").reset_index()),
    "Numeric `model_input_value` is standardised; dummies are 0/1. Base value plus SHAP sum equals the raw margin within 1e-4 for each order.",
    *shap_parts,
    "## 8. Artefacts\n`models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.",
])
