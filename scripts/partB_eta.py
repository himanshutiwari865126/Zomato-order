"""Part B Stage 1: delivery-time regression."""
import csv
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, ParameterSampler, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import BAND_EDGES, BAND_LABELS, eta_validation_split, freq_counts_from, make_pipeline
from src.report import md_table, write

SEED = 42
TARGET = "delivery_time_min"
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
fit_part, val_part = eta_validation_split(train)
freq = freq_counts_from(train)
cv = KFold(5, shuffle=True, random_state=SEED)
data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
y = train[TARGET]
runs = []


def log_run(model, params, cv_mean, cv_std, val, notes=""):
    runs.append({"run_id": f"R{len(runs) + 1:02d}", "model": model, "data_version": data_version,
                 "params_json": json.dumps(params), "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std,
                 "val_rmse": val, "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})


def val_rmse(pipe):
    pipe.fit(fit_part, fit_part[TARGET])
    return root_mean_squared_error(val_part[TARGET], pipe.predict(val_part))


def evaluate(name, params, pipe, notes=""):
    s = -cross_validate(pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error")["test_score"]
    v = val_rmse(pipe)
    log_run(name, params, s.mean(), s.std(), v, notes)
    print(f"{name} {params} cv={s.mean():.4f} val={v:.4f}")
    return s.mean()


candidates = {}  # label -> (cv_rmse, factory, val_rmse)


def candidate(label, factory, params, notes=""):
    score = evaluate(label, params, factory(), notes)
    candidates[f"{label} {json.dumps(params)}"] = (score, factory, runs[-1]["val_rmse"])


# ---- baseline ----
base_test = root_mean_squared_error(test[TARGET], np.full(len(test), y.mean()))
base_cv = [root_mean_squared_error(y.iloc[b], np.full(len(b), y.iloc[a].mean())) for a, b in cv.split(train)]
base_val = root_mean_squared_error(val_part[TARGET], np.full(len(val_part), fit_part[TARGET].mean()))
log_run("baseline_mean", {}, np.mean(base_cv), np.std(base_cv), base_val)
print(f"baseline test RMSE {base_test:.3f}")

# ---- linear regression and rank check ----
lin = make_pipeline(LinearRegression(), freq, True).fit(train, y)
X = lin[:-1].transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])))
print("design rank", rank, "columns incl. intercept", X.shape[1] + 1)
assert rank == X.shape[1] + 1
names = [n.split("__", 1)[1] for n in lin["pre"].get_feature_names_out()]
scale = dict(zip(lin["pre"].transformers_[0][2], lin["pre"].named_transformers_["num"]["scale"].scale_))
coefs = pd.DataFrame({"feature": names, "coef_model_units": lin["model"].coef_})
coefs["per_original_unit"] = [c / scale.get(n, 1.0) for n, c in zip(coefs.feature, coefs.coef_model_units)]
top_coef = coefs.reindex(coefs.coef_model_units.abs().sort_values(ascending=False).index).head(3)
ohe = lin["pre"].named_transformers_["cat"]["onehot"]
baselines = {c: str(v[0]) for c, v in zip(lin["pre"].transformers_[1][2], ohe.categories_)}
candidate("linear_regression", lambda: make_pipeline(LinearRegression(), freq, True), {})

# ---- kNN ----
knn_rows = []
for k in range(3, 32, 2):
    s = -cross_validate(make_pipeline(KNeighborsRegressor(k), freq, True), train, y, cv=cv,
                        scoring="neg_root_mean_squared_error")["test_score"]
    knn_rows.append({"k": k, "cv_rmse_mean": s.mean(), "cv_rmse_std": s.std()})
knn_table = pd.DataFrame(knn_rows)
best_k = int(knn_table.loc[knn_table.cv_rmse_mean.idxmin(), "k"])
candidate("knn", lambda: make_pipeline(KNeighborsRegressor(best_k), freq, True), {"n_neighbors": best_k})

# ---- regularisation ----
alphas = np.logspace(-4, 2, 13)
reg_rows, zeroed = [], []
for label, est, extra in [("ridge", Ridge(), {}), ("lasso", Lasso(max_iter=50000), {}),
                          ("elasticnet", ElasticNet(max_iter=50000), {"model__l1_ratio": [0.2, 0.5, 0.8]})]:
    g = GridSearchCV(make_pipeline(est, freq, True), {"model__alpha": alphas, **extra}, cv=cv,
                     scoring="neg_root_mean_squared_error").fit(train, y)
    coef = g.best_estimator_["model"].coef_
    zero = [n for n, c in zip(names, coef) if c == 0]
    params = {k.split("__")[1]: float(v) for k, v in g.best_params_.items()}
    reg_rows.append({"model": label, "best_params": json.dumps(params), "cv_rmse": -g.best_score_,
                     "zero_coefficients": len(zero)})
    if label == "lasso":
        zeroed = zero
    cls = type(est)
    candidate(label, lambda cls=cls, p=params: make_pipeline(
        cls(**p) if cls is Ridge else cls(max_iter=50000, **p), freq, True), params)
reg_table = pd.DataFrame(reg_rows)

# ---- random forest: OOB versus validation ----
rf_params = {"n_estimators": 200, "min_samples_leaf": 10}
rf = make_pipeline(RandomForestRegressor(oob_score=True, random_state=SEED, **rf_params), freq, False)
rf.fit(fit_part, fit_part[TARGET])
oob = rf["model"].oob_score_
rf_val_r2 = r2_score(val_part[TARGET], rf.predict(val_part))
rf_test_r2 = r2_score(test[TARGET], rf.predict(test))  # reporting only
rf_names = [n.split("__", 1)[1] for n in rf["pre"].get_feature_names_out()]
imp = pd.Series(rf["model"].feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf["model"], rf[:-1].transform(val_part), val_part[TARGET],
                              n_repeats=5, random_state=SEED, scoring="neg_root_mean_squared_error")
perm = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False).head(5)
importance = pd.DataFrame({"rank": range(1, 6), "impurity_feature": imp.index, "impurity": imp.values,
                           "permutation_feature": perm.index, "rmse_increase": perm.values})

# ---- XGBoost with early stopping on the validation split only ----
prep = make_pipeline("passthrough", freq, False)[:-1].fit(fit_part)
es = XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=3, subsample=0.8,
                  early_stopping_rounds=50, random_state=SEED, n_jobs=1)
es.fit(prep.transform(fit_part), fit_part[TARGET],
       eval_set=[(prep.transform(val_part), val_part[TARGET])], verbose=False)
best_iter = int(es.best_iteration)
es_val = root_mean_squared_error(val_part[TARGET], es.predict(prep.transform(val_part)))
es_params = {"n_estimators": best_iter + 1, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.8}
log_run("xgboost_early_stopping", es_params, "", "", es_val,
        "validation-split fit; not cross-validated, so not eligible for selection")

# ---- grid search (random forest) ----
for leaf in [5, 10, 20]:
    for feats in [0.5, 1.0]:
        p = {"n_estimators": 100, "min_samples_leaf": leaf, "max_features": feats}
        candidate("random_forest_grid", lambda p=p: make_pipeline(
            RandomForestRegressor(random_state=SEED, **p), freq, False), p, "exhaustive grid")

# ---- randomised search (XGBoost) ----
space = {"n_estimators": [200, 300, 500, 700], "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
         "max_depth": [2, 3, 4, 5], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
         "min_child_weight": [1, 5, 10], "reg_lambda": [0.5, 1.0, 5.0]}
for p in ParameterSampler(space, 20, random_state=SEED):
    candidate("xgboost_random", lambda p=p: make_pipeline(
        XGBRegressor(random_state=SEED, n_jobs=1, **p), freq, False), p, "randomised search")

# ---- choose by CV, refit, evaluate once ----
chosen = min(candidates, key=lambda c: candidates[c][0])
cv_best, factory, chosen_val = candidates[chosen]
final = factory().fit(train, y)
pred = final.predict(test)
rmse = root_mean_squared_error(test[TARGET], pred)
mae, r2 = mean_absolute_error(test[TARGET], pred), r2_score(test[TARGET], pred)
name, params = chosen.split(" ", 1)
runs.append({"run_id": "FINAL", "model": name, "data_version": data_version, "params_json": params,
             "cv_rmse_mean": cv_best, "cv_rmse_std": "", "val_rmse": chosen_val, "test_rmse": rmse,
             "test_mae": mae, "test_r2": r2, "notes": "chosen by lowest CV RMSE; refit on all training rows"})
with open("experiments/experiment_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=runs[0])
    w.writeheader()
    w.writerows(runs)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
assert size < 25
print("loaded model, 5 predictions:", joblib.load("models/eta_pipeline.joblib").predict(test.head()).round(2))
reduction = 100 * (1 - rmse / base_test)
print(f"chosen {chosen}; test RMSE {rmse:.3f} MAE {mae:.3f} R2 {r2:.3f}; reduction {reduction:.1f}%; {size:.3f} MB {sha}")

# ---- serving confidence: share of validation errors within 10 minutes, by distance band ----
val_pred = factory().fit(fit_part, fit_part[TARGET]).predict(val_part)
hit = np.abs(val_part[TARGET].to_numpy() - val_pred) <= 10
vband = pd.cut(val_part.distance_km, BAND_EDGES, labels=BAND_LABELS)
conf = {b: float(hit[(vband == b).to_numpy()].mean()) for b in BAND_LABELS}
json.dump({"tolerance_min": 10, "by_band": conf}, open("app/eta_confidence.json", "w"), indent=2)
print("eta confidence by band:", conf)

# ---- residual and segment analysis ----
res = test[TARGET].to_numpy() - pred


def segment(mask, label):
    return {"segment": label, "n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(res[mask] ** 2))),
            "residual_mean": float(res[mask].mean()), "residual_std": float(res[mask].std(ddof=1))}


by_city = pd.DataFrame([segment((test.city == c).to_numpy(), c) for c in sorted(test.city.unique())])
band = pd.cut(test.distance_km, BAND_EDGES, labels=BAND_LABELS)
by_band = pd.DataFrame([segment((band == b).to_numpy(), b) for b in BAND_LABELS]
                       + [segment(test.distance_km.isna().to_numpy(), "distance missing")])
stds = by_band.residual_std.iloc[:3].tolist()
widening = stds[0] < stds[1] < stds[2]
worst = by_band.loc[by_band.rmse.idxmax()]

register = pd.DataFrame([
    ("order_id", "excluded", "identifier; carries no causal signal"),
    ("customer_id", "excluded", "identifier; no customer-history feature was built"),
    ("delivery_time_min", "excluded", "the target"),
    ("cancelled", "excluded", "outcome known only after the order finishes"),
    ("refund_issued", "excluded", "recorded after the outcome; leaks cancellation"),
    ("prep_time_min", "excluded", "measured kitchen time is only known once cooking ends; restaurants.avg_prep_min is used instead"),
    ("rider_load", "kept", "assumption: dispatch knows the assigned or candidate rider's queue when the estimate is shown"),
    ("order_ts", "replaced", "used only through hour, peak flag and cyclical encoding"),
    ("is_value_outlier", "excluded", "audit flag added in Part A, not a raw order column"),
], columns=["column", "status", "reason"])

write("reports/partB_eta_model.md", [
    "# Part B Stage 1 - Delivery-time model",
    "## 1. Problem framing\n"
    "Brief: show customers a delivery time they can trust. ML problem: supervised regression of `delivery_time_min` "
    "from information available when the order is placed. Metric: RMSE (minutes), which punishes large misses, the ones that damage trust. "
    f"Baseline: predict the training mean for everyone; test RMSE **{base_test:.3f}** min. "
    f"Success criterion: at least 30% lower, i.e. at most **{0.7 * base_test:.3f}** min.",
    "## 2. Features and leakage register\n`build_features` joins restaurant data, derives hour, peak flag (19-21), sine/cosine of hour, "
    "restaurant frequency, `distance_x_rain` and a distance band. Frequency counts are computed once on the whole training set; "
    "they use no target, so this does not leak labels into cross-validation. All imputation, scaling and encoding sit inside the pipeline.",
    md_table(register),
    f"Linear design matrix (with intercept) rank **{rank}** of **{X.shape[1] + 1}** columns: full column rank.",
    "## 3. Linear and k-nearest-neighbour models", md_table(top_coef),
    "`per_original_unit` divides a scaled coefficient by the feature's standard deviation, giving minutes per unit (per km for distance). "
    f"A dummy coefficient is the difference in minutes from the dropped category. Dropped categories: {baselines}. "
    "Distance also enters through `distance_x_rain` and the bands, so its main coefficient is the effect in dry weather within a band.",
    "Reading the three: " + "; ".join(
        (f"`{r.feature}` adds {r.per_original_unit:.1f} minutes compared with `{baselines['weather']}` weather"
         if r.feature.startswith("weather_") else f"each extra unit of `{r.feature}` adds {r.per_original_unit:.1f} minutes")
        for r in top_coef.itertuples()) + " (other features held fixed).",
    md_table(knn_table), f"Chosen k = **{best_k}**.",
    "## 4. Regularisation", md_table(reg_table),
    f"Lasso sets {len(zeroed)} coefficients to exactly zero: {', '.join(zeroed) or 'none'}. A zeroed dummy means no different from its baseline category. "
    "The L1 penalty has a corner at zero, so the optimum can sit exactly there; Ridge's squared penalty is smooth, its pull fades as a coefficient "
    "approaches zero, and it only shrinks.",
    "## 5. Tree ensembles",
    f"Random forest (80% part): out-of-bag R2 **{oob:.4f}**, validation R2 **{rf_val_r2:.4f}** (test R2 {rf_test_r2:.4f}, reporting only). "
    f"XGBoost early stopping on the same split: best iteration **{best_iter}**, validation RMSE {es_val:.3f}.",
    md_table(importance),
    "The two rankings can disagree because impurity importance is measured on training splits and favours features with many distinct values, "
    "whereas permutation importance measures the loss of accuracy on unseen rows and shares credit between correlated features.",
    "## 6. Protocol and tracking\n5-fold CV (shuffle, seed 42) on the training set selects; one 80/20 validation split gives `val_rmse`; "
    f"the test set scores only the final model. Grid search: random forest. Randomised search: 20 XGBoost configurations. "
    f"{len(runs)} runs are in `experiments/experiment_log.csv`. Chosen: **{chosen}** (CV RMSE {cv_best:.3f}).",
    "## 7. Test results and segments",
    f"FINAL: test RMSE **{rmse:.3f}**, MAE **{mae:.3f}**, R2 **{r2:.3f}**. Reduction against baseline: **{reduction:.1f}%** "
    f"({'meets' if reduction >= 30 else 'does NOT meet'} the 30% target). Residual mean {res.mean():.3f}, standard deviation {res.std(ddof=1):.3f}.",
    md_table(by_city), md_table(by_band),
    f"Bands: short <= 3 km, medium 3-6 km, long > 6 km. Residual spread by band: {stds[0]:.2f}, {stds[1]:.2f}, {stds[2]:.2f} min, "
    + ("so errors widen with distance: a long trip should be shown as a range, wider than for a short one."
       if widening else "so there is no steady widening with distance in these bands."),
    f"In business terms, a typical estimate is off by about {mae:.0f} minutes. Limitations: the data is synthetic and covers four months, "
    f"and the model cannot see live traffic or kitchen delays. It is least reliable for the `{worst.segment}` segment (RMSE {worst.rmse:.2f} min).",
    "When distance is missing the pipeline substitutes the median for the strongest predictor, so those estimates are much weaker. "
    "A product should recompute distance before quoting a time, or show a wide range.",
    "## 8. Artefact",
    f"`models/eta_pipeline.joblib`, {size:.3f} MB, SHA-256 `{sha}`. A joblib file can execute code on load, so never load one from an untrusted source.",
])
