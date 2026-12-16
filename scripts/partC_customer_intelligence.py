"""Part C: segmentation, anomaly detection and item-based recommendation."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemCF
from src.report import md_table, write

SEED = 42
cust = pd.read_csv("data/customers.csv")
cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[cols])


def dunn(X, labels):
    groups = [X[labels == k] for k in np.unique(labels)]
    between = min(cdist(a, b).min() for i, a in enumerate(groups) for b in groups[i + 1:])
    within = max(pdist(g).max() for g in groups)
    return between / within


models, rows = {}, []
for k in range(2, 8):
    models[k] = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    rows.append({"K": k, "wcss": models[k].inertia_, "dunn": dunn(Z, models[k].labels_)})
ktab = pd.DataFrame(rows)
ktab["wcss_drop_pct"] = -ktab.wcss.pct_change() * 100
K = 3  # read from the table: the elbow; checked below
km = models[K]
drops = ktab.set_index("K").wcss_drop_pct
assert drops[3] > 2 * drops[4], "elbow no longer at 3; revisit K"
cust["segment"] = km.labels_
prof = cust.groupby("segment")[cols].mean()
prof.insert(0, "size", cust.segment.value_counts().sort_index())

names, actions = {}, {}
promo_seg = prof.promo_share.idxmax()
premium_seg = prof.avg_order_value_inr.idxmax()
for s in prof.index:
    if s == promo_seg:
        names[s] = "Frequent deal seekers"
        actions[s] = "Replace blanket discounts with a capped loyalty reward and measure margin per order."
    elif s == premium_seg:
        names[s] = "Premium late-night diners"
        actions[s] = "Offer a premium restaurant collection after 9 pm and make sure rider supply covers late hours."
    else:
        names[s] = "Occasional budget customers"
        actions[s] = "Send a time-limited second-order nudge with low-ticket meal combos."
prof.insert(0, "business_name", [names[s] for s in prof.index])
prof["action"] = [actions[s] for s in prof.index]

pca = PCA().fit(Z)
evr = pd.DataFrame({"component": [f"PC{i}" for i in range(1, 5)], "explained_variance_ratio": pca.explained_variance_ratio_,
                    "cumulative": np.cumsum(pca.explained_variance_ratio_)})
assert abs(evr.explained_variance_ratio.sum() - 1) < 1e-6
n95 = int(np.argmax(evr.cumulative.to_numpy() >= 0.95) + 1)
cent = pca.transform(km.cluster_centers_)[:, :2]
centroids = pd.DataFrame({"segment": range(K), "name": [names[s] for s in range(K)], "PC1": cent[:, 0], "PC2": cent[:, 1]})

# ---- anomalies ----
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
feats = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X = orders[feats].fillna(orders[feats].median())
truth = orders.order_id.isin(pd.read_csv("data/anomaly_truth.csv").order_id).astype(int).to_numpy()
v = X.order_value_inr
z = (v - v.mean()) / v.std()
q1, q3 = v.quantile([0.25, 0.75])


def score(flag):
    flag = np.asarray(flag).astype(int)
    p, r, f, _ = precision_recall_fscore_support(truth, flag, average="binary", zero_division=0)
    return {"flagged": int(flag.sum()), "true_positives": int((flag & truth).sum()),
            "precision": p, "recall": r, "f1": f}


def forest(c):
    return IsolationForest(contamination=c, random_state=SEED).fit(X).predict(X) == -1


anom = pd.DataFrame([{"method": "z-score (|z|>3)", **score(z.abs() > 3)},
                     {"method": "IQR 1.5", **score((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1)))},
                     {"method": "isolation forest 0.01", **score(forest(0.01))}])
cont = pd.DataFrame([{"contamination": c, **score(forest(c))} for c in (0.005, 0.01, 0.02)])
best = anom.loc[anom.f1.idxmax()]
sk = skew(v)
truth_share = truth.mean() * 100

# ---- recommender ----
ratings = pd.read_csv("data/interactions.csv")
sparsity = 1 - len(ratings) / (3000 * 80)
tr, te = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF().fit(tr)
rmse_global = root_mean_squared_error(te.rating, np.full(len(te), tr.rating.mean()))
rmse_item = root_mean_squared_error(te.rating, [cf.predict(u, i) for u, i in zip(te.user_id, te.restaurant_id)])
full = ItemCF().fit(ratings)
recs = []
for u in (1, 2, 3):
    for rank, (i, p) in enumerate(full.top_n(u, 5), 1):
        recs.append({"user_id": u, "rank": rank, "restaurant_id": i, "predicted_rating": p,
                     "user_ratings_count": int((ratings.user_id == u).sum())})
recs = pd.DataFrame(recs)
print(ktab.to_string(index=False)); print(anom.to_string(index=False)); print(cont.to_string(index=False))
print(f"skew {sk:.2f}; sparsity {sparsity:.4f}; RMSE global {rmse_global:.4f} item {rmse_item:.4f}")
print(recs.to_string(index=False))

zrow = anom.iloc[0]
write("reports/partC_customer_intelligence.md", [
    "# Part C - Segmentation, anomaly detection and recommendation",
    "## 1. Segmentation", md_table(ktab),
    f"**K = {K}.** Within-cluster sum of squares falls {drops[3]:.1f}% going from 2 to 3 clusters but only {drops[4]:.1f}% from 3 to 4, so the elbow is at 3. "
    f"The Dunn index at K=3 is {ktab.dunn[1]:.4f} (the highest value is at K={int(ktab.K[ktab.dunn.idxmax()])}); "
    "Dunn depends on single extreme point pairs, so it is read together with the elbow.",
    "## 2. Segment profiles (unscaled means)", md_table(prof.reset_index()),
    "## PCA", md_table(evr), f"Components needed for 95% of the variance: **{n95}**.", "Cluster centroids in PC1-PC2:", md_table(centroids),
    "Limitation: PCA only finds straight-line directions of maximum variance, which need not be the directions that separate customer groups. "
    "Its components mix all four behaviours, so they are harder to explain to marketing than the original columns.",
    "## 3. Anomaly detection (all cleaned orders)", md_table(anom),
    "## 4. Sensitivity of the isolation forest", md_table(cont),
    f"Deploy **{best.method}**: highest F1 ({best.f1:.3f}; precision {best.precision:.3f}, recall {best.recall:.3f}) in the table above. "
    f"A z-score rule fails when data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other. "
    f"Skew is strong here (order value skew {skew(v):.1f}), but extremes are only about {truth_share:.1f}% of rows and the z-score rule "
    f"reaches recall {zrow.recall:.3f}, so " + ("masking is not severe in this data." if zrow.recall >= 0.9 else "masking is visibly hurting it.")
    + " The perfect separation reflects injected baskets far above normal ones; real fraud would likely be subtler.",
    "## 5. Item-based collaborative filtering",
    f"Sparsity: **{sparsity:.4f}** ({len(ratings)} ratings, 3000 users x 80 restaurants). 80/20 random split, seed 42.",
    "Neighbour rule: restaurants the user rated in training with positive similarity to the target, at most 10 highest (ties: smaller id); "
    "prediction = user mean + sum(sim x centred rating) / sum(|sim|); no neighbour: user mean; unknown user: global mean.",
    md_table(pd.DataFrame({"predictor": ["global mean", "item-based CF"], "test_rmse": [rmse_global, rmse_item]})),
    f"The item-based predictor is {'lower' if rmse_item < rmse_global else 'NOT lower'}. With {sparsity:.0%} of cells empty, each user has only a few ratings, "
    "yet restaurant-to-restaurant similarity pools evidence from many users and recovers taste groups that one global average cannot.",
    "Top 5 per user (refit on all ratings, already-rated restaurants excluded):", md_table(recs),
    "A user with very few ratings gets many predictions equal to their mean, so the smaller-id tie-break decides the order.",
])
