import copy
import json
import os
from functools import partial

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partB_neural_challenger.md")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
FN_COST, FP_COST = 120, 15

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_all, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()

# same fitted preprocessing as Stage 2 (the saved pipeline minus its model), as dense float32 arrays
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
pre = cancel_pipe[:-1]
X_all = np.asarray(pre.transform(train), dtype=np.float32)
X_te = np.asarray(pre.transform(test), dtype=np.float32)
d = X_all.shape[1]

# 20% of the training set held out as validation (stratified, seed 42)
i_tr, i_val = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_all, random_state=SEED)
X_tr, y_tr, X_val, y_val = X_all[i_tr], y_all[i_tr], X_all[i_val], y_all[i_val]


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(d, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        for m in (self.fc1, self.fc2, self.out):             # He (Kaiming) initialisation
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))                # batch norm BEFORE the activation
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                        # output layer: no batch norm, no ReLU


model = MLP(d)
formula = (d * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + (2 * 64) + (2 * 32)   # linear layers + BN scale/shift
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"input features: {d} | parameters by formula: {formula} | by sum(p.numel()): {counted} -> equal")

pos_weight = torch.tensor(float((y_tr == 0).sum() / (y_tr == 1).sum()))
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=256, shuffle=True, generator=g)
Xv_t = torch.from_numpy(X_val)

best_pr, best_state, wait, history, stopped = -1.0, None, 0, [], None
for epoch in range(1, 61):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                 # 1. zero the gradients
        logits = model(xb)                    # 2. forward pass
        loss = criterion(logits, yb)          # 3. loss
        loss.backward()                       # 4. backward pass
        optimizer.step()                      # 5. optimiser step
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():                     # evaluation without gradient tracking
        val_pr = average_precision_score(y_val, torch.sigmoid(model(Xv_t)).numpy())
    lr = optimizer.param_groups[0]["lr"]
    history.append({"epoch": epoch, "train_loss": total / len(X_tr), "val_pr_auc": val_pr, "learning_rate": f"{lr:.6f}"})
    print(f"epoch {epoch:2d}  loss={total / len(X_tr):.4f}  val PR-AUC={val_pr:.4f}  lr={lr:.6f}")
    scheduler.step(val_pr)
    if val_pr > best_pr + 1e-6:
        best_pr, best_state, wait, best_epoch = val_pr, copy.deepcopy(model.state_dict()), 0, epoch
    else:
        wait += 1
        if wait >= 8:
            stopped = epoch
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_pr:.4f})")
            break

os.makedirs("models", exist_ok=True)
torch.save(best_state, "models/cancel_mlp.pt")
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    val_logits = model(Xv_t)
fresh = MLP(d)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
fresh.eval()
with torch.no_grad():
    fresh_logits = fresh(Xv_t)
assert torch.max(torch.abs(val_logits - fresh_logits)).item() < 1e-6
print("checkpoint reload assertion passed (validation logits match within 1e-6)")


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_proba = torch.sigmoid(val_logits).numpy()
nn_thr = float(grid[int(np.argmin([cost_per_1000(y_val, val_proba >= t) for t in grid]))])   # validation only
with torch.no_grad():
    nn_te = torch.sigmoid(model(torch.from_numpy(X_te))).numpy()
lr_thr = json.load(open("models/cancel_threshold.json"))["threshold"]                         # Stage 2 rule
lr_te = cancel_pipe.predict_proba(test)[:, 1]

rows = []
for name, p, t in [("Logistic regression (Stage 2)", lr_te, lr_thr), ("Neural network (MLP)", nn_te, nn_thr)]:
    pred = p >= t
    rows.append({"model": name, "threshold": t, "pr_auc": average_precision_score(y_te, p),
                 "recall": recall_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
                 "cost_inr_per_1000": cost_per_1000(y_te, pred)})
cmp = pd.DataFrame(rows)
print(cmp.to_string(index=False))

hist = pd.DataFrame(history)
write_section("architecture", "# Part B Stage 3: neural-network challenger\n\n"
              f"Architecture: {d} inputs -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). "
              "He (Kaiming) initialisation on the linear layers; BCE-with-logits loss with a positive-class weight "
              f"of {float(pos_weight):.2f}; Adam (lr 0.001); batches of 256; ReduceLROnPlateau (factor 0.5, patience 3) "
              "on validation PR-AUC; early stopping with patience 8 and a cap of 60 epochs. Inputs come from the same "
              "fitted preprocessing as the Stage 2 pipeline. Validation = stratified 20% of the training set (seed 42).\n\n"
              f"Parameter count by formula (linear layers + batch-norm scale and shift): {formula}; "
              f"by sum(p.numel()): {counted}; asserted equal.\n")
write_section("training", "## Training log\n\n" + md(hist) +
              (f"\n\nEarly stopping triggered at epoch {stopped}; best epoch {best_epoch} "
               f"(validation PR-AUC {best_pr:.4f}). " if stopped else f"\n\nRan all 60 epochs; best epoch {best_epoch}. ") +
              "The best weights were saved with torch.save(model.state_dict(), 'models/cancel_mlp.pt'), reloaded "
              "into a freshly built model, and the validation logits matched within 1e-6 (asserted).\n")
write_section("comparison", "## Comparison on the test set\n\n"
              "Both thresholds follow the Stage 2 rule (lowest expected cost): the logistic regression uses the saved "
              "threshold from out-of-fold training predictions; the network's threshold was chosen on its validation "
              "predictions. The test set was used only to report these figures.\n\n" + md(cmp) + "\n")
              