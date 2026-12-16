"""Part A: clean, split, impute, merge, explore and test hypotheses; writes the audit report."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, check_clean, clean_orders, flag_outliers, impute_train_test,
                          load_raw, missing_cells)
from src.report import md_table, write

SEED = 42
raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_clean(clean)
print("cleaned rows:", len(clean))

train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test, fences = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_out = (int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum()))
log.append({"step": "outlier flag (train)", "rows": len(train), "missing_cells": missing_cells(train)})
log.append({"step": "outlier flag (test)", "rows": len(test), "missing_cells": missing_cells(test)})
tr, te, fill = impute_train_test(train, test)
tr.to_csv("data/train_imputed.csv", index=False)
te.to_csv("data/test_imputed.csv", index=False)
log.append({"step": "imputation (train)", "rows": len(tr), "missing_cells": missing_cells(tr)})
log.append({"step": "imputation (test)", "rows": len(te), "missing_cells": missing_cells(te)})
print(pd.DataFrame(log).to_string(index=False))
print("fences:", fences, "outliers train/test:", n_out, "fill:", fill)

# ---- merge (training only) ----
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns="city")
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all()
assert (m["_merge_customer"] != "left_only").all()
by_cw = m.groupby(["city", "weather"]).agg(mean_delivery=("delivery_time_min", "mean"),
                                            orders=("order_id", "size"),
                                            cancel_rate=("cancelled", "mean")).reset_index()
over60 = (m.assign(over60=m.delivery_time_min > 60).groupby("city")["over60"].mean() * 100)

# ---- NumPy recomputation, no row loops ----
t = tr["delivery_time_min"].to_numpy()
city = tr["city"].to_numpy(dtype=str)
weather = tr["weather"].to_numpy(dtype=str)
cities, weathers = np.array(CITIES), np.array(["clear", "heavy_rain", "rain"])
C = city[:, None] == cities[None, :]          # rows x 5 Boolean mask
W = weather[:, None] == weathers[None, :]     # rows x 3 Boolean mask
np_over60 = (C & (t > 60)[:, None]).sum(axis=0) / C.sum(axis=0) * 100
cube = C[:, :, None] & W[:, None, :]          # rows x 5 x 3
np_mean = (cube * t[:, None, None]).sum(axis=0) / cube.sum(axis=0)
pd_mean = by_cw.pivot(index="city", columns="weather", values="mean_delivery").loc[cities, weathers]
diff1 = np.abs(np_over60 - over60.loc[cities].to_numpy()).max()
diff2 = np.abs(np_mean - pd_mean.to_numpy()).max()
assert diff1 < 1e-6 and diff2 < 1e-6
print(f"max abs diff: over-60 {diff1:.2e}, 5x3 matrix {diff2:.2e}")

# ---- EDA (training only) ----
skew = pd.DataFrame([{"column": c, "skew_raw": stats.skew(tr[c]), "skew_log": stats.skew(np.log(tr[c]))}
                     for c in ["delivery_time_min", "order_value_inr"]])
num = m.select_dtypes("number").drop(columns=["delivery_time_min", "order_id", "customer_id",
                                              "restaurant_id", "cancelled", "refund_issued"])
corr = num.corrwith(m["delivery_time_min"])
top3 = corr.loc[corr.abs().sort_values(ascending=False).index[:3]]
top3 = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

dedup = raw.drop_duplicates()
value_text = dedup.order_value_inr.astype(str).str.startswith("INR").sum()
dayfirst = dedup.order_ts.str.contains("/").sum()
city_bad = (~dedup.city.isin(CITIES)).sum()
quality = pd.DataFrame([
    ("accuracy", "items = 0 or negative distance_km",
     int(((dedup["items"] == 0) | (dedup.distance_km < 0)).sum()), "step 4"),
    ("completeness", "empty distance/prep/rider_load cells and text NA in weather (cells)",
     missing_cells(dedup.assign(weather=dedup.weather.replace("NA", np.nan))),
     "step 2 (NA to missing); training-set imputation afterwards"),
    ("consistency", "day-first dates / city variants / values stored as text",
     f"{dayfirst} / {city_bad} / {value_text}", "steps 2 and 3"),
    ("timeliness", "timestamps outside 2026-01-01 to 2026-04-30 (none found)",
     int((~clean.order_ts.between("2026-01-01", "2026-04-30 23:59")).sum()), "step 3 (checked by assertion)"),
], columns=["dimension", "defect", "affected_rows", "fixed_by"])

# ---- hypothesis tests (imputed training set) ----
a = tr.loc[tr.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
b = tr.loc[tr.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sa, sb = stats.shapiro(a), stats.shapiro(b)
normal = sa.pvalue > 0.05 and sb.pvalue > 0.05
if normal:
    two_name, two = "independent two-sample t-test", stats.ttest_ind(a, b)
else:
    two_name, two = "Mann-Whitney U test", stats.mannwhitneyu(a, b)
groups = [g.delivery_time_min.to_numpy() for _, g in tr.groupby("city")]
if normal:
    k_name, k = "one-way ANOVA", stats.f_oneway(*groups)
else:
    k_name, k = "Kruskal-Wallis test", stats.kruskal(*groups)
obs = pd.crosstab(tr.payment_mode, tr.cancelled)
chi2, p_chi, dof, exp = stats.chi2_contingency(obs)
exp = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
x, s, n = tr.delivery_time_min.mean(), tr.delivery_time_min.std(), len(tr)
ci = (x - 1.96 * s / np.sqrt(n), x + 1.96 * s / np.sqrt(n))


def dec(p, yes, no):
    return yes if p < 0.05 else no


print(f"shapiro p: {sa.pvalue:.3g}, {sb.pvalue:.3g}; {two_name} stat={two.statistic:.1f} p={two.pvalue:.3g}")
print(f"{k_name} stat={k.statistic:.3f} p={k.pvalue:.3g}; chi2={chi2:.2f} dof={dof} p={p_chi:.3g}; CI={ci}")

write("reports/partA_data_audit.md", [
    "# Part A - Data audit",
    f"Cleaned rows: **{len(clean)}**. Split: {len(train)} training / {len(test)} test (seed 42, stratified on `cancelled`). "
    "Every fence, median, mode, skewness figure, correlation and test below uses the **training set only**; "
    "the test set only receives the training-set fences and fill values.",
    "## Cleaning-step log", md_table(pd.DataFrame(log)),
    f"Outlier fences (training IQR): {fences[0]:.1f} to {fences[1]:.1f} INR. Flagged rows: training **{n_out[0]}**, "
    f"test **{n_out[1]}**. Flagged rows are kept because extreme baskets are the subject of Part C.",
    "Training fill values: " + ", ".join(f"{k_}={v}" for k_, v in fill.items()) + ".",
    "## Merged table: city x weather (training)", md_table(by_cw, digits=4),
    "## Orders above 60 minutes by city (training, %)",
    md_table(over60.rename("pct_over_60").reset_index()),
    f"NumPy versus pandas maximum absolute difference: per-city percentage {diff1:.2e}, 5x3 matrix {diff2:.2e}.",
    "## Skewness before and after log", md_table(skew),
    "Order value has a very long right tail (the large injected baskets), which the log transform greatly reduces but does not remove; "
    "delivery time is only moderately right-skewed and becomes close to symmetric after the log.",
    "## Three features most correlated with delivery time", md_table(top3),
    "## Data-quality dimensions", md_table(quality),
    "## Hypothesis tests (alpha = 0.05)",
    "### 1. Delivery time, clear versus rain (500 rows each)\n"
    f"- Normality (Shapiro-Wilk). H0: the sample is normal. H1: it is not. Clear: W={sa.statistic:.4f}, p={sa.pvalue:.3g}. "
    f"Rain: W={sb.statistic:.4f}, p={sb.pvalue:.3g}. "
    + ("Both look normal, so a t-test is used." if normal else "At least one sample departs from normality, so a rank test is used.")
    + f"\n- {two_name}. H0: clear and rain delivery times come from the same distribution (equal means/typical values). "
    f"H1: they differ. Statistic={two.statistic:.1f}, p={two.pvalue:.3g}. Mean clear={a.mean():.2f}, rain={b.mean():.2f} min.\n"
    "- Decision: " + dec(two.pvalue, "rain changes delivery time, so the estimate shown to customers must account for weather.",
                         "there is not enough evidence that rain changes delivery time."),
    f"### 2. Delivery time across five cities ({k_name})\n- H0: all cities have the same typical delivery time. H1: at least one differs.\n"
    f"- Statistic={k.statistic:.3f}, p={k.pvalue:.3g}.\n- Decision: "
    + dec(k.pvalue, "cities differ, so operations targets and estimates should be set per city.",
          "no city difference is detectable, so one delivery-time promise can be used across cities; this is not proof they are identical."),
    "### 3. Payment mode and cancellation (chi-square test of independence)\n"
    "- H0: payment mode and cancellation are independent. H1: they are associated.\n"
    f"- Chi-square={chi2:.2f}, dof={dof}, p={p_chi:.3g}.\n\nObserved:\n\n{md_table(obs, index=True)}\n\nExpected:\n\n"
    f"{md_table(exp, index=True, digits=1)}\n\n- Decision: "
    + dec(p_chi, "cancellation risk differs by payment mode, so payment mode is worth using when choosing which orders to confirm.",
          "there is no evidence that payment mode matters for cancellation.")
    + "\n- An association is not causation: customers who choose a payment mode may differ in other ways (basket, location, habit) that drive cancellation.",
    "### 4. 95% confidence interval for mean delivery time\n"
    f"- Mean={x:.3f}, s={s:.3f}, n={n}; interval = [{ci[0]:.3f}, {ci[1]:.3f}] minutes.\n"
    "- Interpretation: if we repeated the sampling many times and built an interval this way each time, about 95% of those intervals would contain the true mean.\n"
    "- Type I error in test 1: concluding rain changes delivery time when it does not. "
    "Type II error: concluding we see no rain effect when rain really does change delivery time.",
])
