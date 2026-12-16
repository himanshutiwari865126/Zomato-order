"""Part B Stage 3: PyTorch challenger to the cancellation model."""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.costs import cost_per_1000, sweep_thresholds
from src.report import md_table, write

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)


class CancelMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


def logits_of(model, X):
    model.eval()
    with torch.no_grad():
        return model(X)


train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
tree = joblib.load("models/cancel_pipeline.joblib")
prep = tree[:2]  # the fitted build_features + preprocessing steps of Stage 2
to_tensor = lambda df: torch.tensor(np.asarray(prep.transform(df), dtype=np.float32))
X_all, X_test = to_tensor(train), to_tensor(test)
y_all = train.cancelled.to_numpy(dtype=np.float32)
y_test = test.cancelled.to_numpy()
i_tr, i_va = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=SEED)
Xtr, Xva = X_all[i_tr], X_all[i_va]
ytr, yva = torch.tensor(y_all[i_tr]), y_all[i_va]

n_in = X_all.shape[1]
model = CancelMLP(n_in)
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_torch = sum(p.numel() for p in model.parameters())
print(f"inputs {n_in}; parameters by formula {by_formula}, by torch {by_torch}")
assert by_formula == by_torch

pos_weight = torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()))
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

history, best_ap, best_epoch, wait, stopped = [], -1.0, 0, 0, None
for epoch in range(1, 61):
    model.train()
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()              # 1 zero gradients
        out = model(xb)              # 2 forward
        loss = loss_fn(out, yb)      # 3 loss
        loss.backward()              # 4 backward
        opt.step()                   # 5 update
        total += loss.item() * len(yb)
    val_ap = average_precision_score(yva, logits_of(model, Xva).numpy())
    lr = opt.param_groups[0]["lr"]
    history.append({"epoch": epoch, "train_loss": total / len(ytr), "val_pr_auc": val_ap, "lr": lr})
    sched.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= 8:
            stopped = epoch
            break
best_model = CancelMLP(n_in)
best_model.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
ref = logits_of(best_model, Xva)
again = CancelMLP(n_in)
again.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
assert torch.allclose(ref, logits_of(again, Xva), atol=1e-6, rtol=0)
assert abs(average_precision_score(yva, ref.numpy()) - best_ap) < 1e-6
print(f"checkpoint reload OK; best epoch {best_epoch}, val PR-AUC {best_ap:.4f}, stopped at {stopped}")

# thresholds: chosen without the test set
val_prob = torch.sigmoid(ref).numpy()
sw = sweep_thresholds(yva, val_prob)
t_nn = float(sw.loc[sw.cost.idxmin(), "threshold"])
cfg = json.load(open("models/cancel_threshold.json"))
rows = []
for name, prob, t in [(cfg["model"], tree.predict_proba(test)[:, 1], cfg["threshold"]),
                      ("neural_mlp", torch.sigmoid(logits_of(best_model, X_test)).numpy(), t_nn)]:
    pred = (prob >= t).astype(int)
    rows.append({"model": name, "threshold": t, "test_pr_auc": average_precision_score(y_test, prob),
                 "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
                 "cost_inr_per_1000": cost_per_1000(y_test, pred)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
a, b = rows
cheaper = a if a["cost_inr_per_1000"] <= b["cost_inr_per_1000"] else b
ranker = a if a["test_pr_auc"] >= b["test_pr_auc"] else b
write("reports/partB_neural_challenger.md", [
    "# Part B Stage 3 - Neural-network challenger",
    f"Architecture: {n_in} inputs, Linear(64)-BatchNorm-ReLU, Linear(32)-BatchNorm-ReLU, Linear(1). He initialisation. "
    f"Parameters by formula **{by_formula}**, by `sum(p.numel())` **{by_torch}** (equal).",
    f"Loss: BCE with logits, positive weight {pos_weight:.2f}. Adam (lr 0.001), batch 256, ReduceLROnPlateau (factor 0.5, patience 3), "
    "early stopping on validation PR-AUC (patience 8, cap 60). Validation: stratified 20% of training, seed 42. "
    "The preprocessing is the one fitted in Stage 2 on all training rows, as the brief requires, so validation rows influenced scaling (not labels).",
    "## Epochs", md_table(pd.DataFrame(history)),
    (f"Early stopping triggered at epoch {stopped}" if stopped else "The 60-epoch cap was reached")
    + f"; best weights are from epoch {best_epoch}. Reloading them into a fresh model reproduces the validation logits within 1e-6.",
    "## Test comparison",
    md_table(table),
    "The tree threshold comes from training out-of-fold predictions; the network threshold from its validation predictions.",
    "## Recommendation",
    f"Serve **{a['model']}**. PR-AUC {a['test_pr_auc']:.3f} versus {b['test_pr_auc']:.3f} for the network; cost INR {a['cost_inr_per_1000']:.0f} "
    f"versus {b['cost_inr_per_1000']:.0f} per 1,000 orders (cheaper: {cheaper['model']}). With only {int(y_test.sum())} test cancellations, "
    "small gaps may be noise. The tree model has exact SHAP explanations for operations, needs no PyTorch in the serving image, "
    "and has no epoch or learning-rate schedule to maintain. The network should replace it only if it wins clearly on later data.",
])
print("stronger ranker:", ranker["model"], "| cheaper:", cheaper["model"])
