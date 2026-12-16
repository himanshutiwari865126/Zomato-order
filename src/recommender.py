"""Item-based collaborative filtering with mean-centred cosine similarity."""
import numpy as np
import pandas as pd


class ItemCF:
    def fit(self, ratings: pd.DataFrame, k: int = 10):
        self.k = k
        self.global_mean = float(ratings.rating.mean())
        matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
        self.items = matrix.columns.to_numpy()          # sorted by restaurant_id
        self.user_mean = matrix.mean(axis=1)
        self.centred = matrix.sub(self.user_mean, axis=0)
        C = self.centred.fillna(0).to_numpy()
        norm = np.linalg.norm(C, axis=0)
        denom = np.outer(norm, norm)
        self.sim = np.divide(C.T @ C, denom, out=np.zeros_like(denom), where=denom > 0)
        self.col = {i: n for n, i in enumerate(self.items)}
        return self

    def predict(self, user: int, item: int) -> float:
        if user not in self.user_mean.index:
            return self.global_mean
        mean = float(self.user_mean.loc[user])
        if item not in self.col:
            return mean
        row = self.centred.loc[user].to_numpy()
        sims = self.sim[self.col[item]]
        idx = np.flatnonzero(~np.isnan(row) & (sims > 0))
        if len(idx) == 0:
            return mean
        # stable sort on -similarity keeps the smaller restaurant_id first among ties
        idx = idx[np.argsort(-sims[idx], kind="stable")][: self.k]
        return mean + float(sims[idx] @ row[idx] / np.abs(sims[idx]).sum())

    def top_n(self, user: int, n: int = 5) -> list:
        rated = set(self.centred.columns[self.centred.loc[user].notna()])
        scored = [(int(i), self.predict(user, i)) for i in self.items if i not in rated]
        scored.sort(key=lambda t: (-round(t[1], 6), t[0]))
        return scored[:n]
