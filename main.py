# ============================================================
# main.py (single file)
# - Optional: 5-fold Stratified CV + 5-fold GroupKFold CV (quiet epoch logs).
# - Final: full-train seed ensemble -> submission + predictions CSV (verbose logs).
# ============================================================
import random as r
r.seed(1)

import os
import warnings
warnings.filterwarnings("ignore")

import random as pyrandom
from typing import Sequence, Optional

import numpy as np
import pandas as pd

os.environ["PYTHONHASHSEED"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score


# =========================
# 0) GLOBAL SETTINGS
# =========================
N_FEATURES: int = 1793
N_CLASSES: int = 4

RUN_CV: bool = True

SEED_LIST: Sequence[int] = [1, 3, 5]
FINAL_EPOCHS: int = 75
CV_EPOCHS: int = FINAL_EPOCHS  # Keep identical to final training configuration.

TRAIN_BATCH: int = 256
PRED_BATCH: int = 512
NUM_WORKERS: int = 0

CLIP_VALUE: float = 1e6

USE_AMP: bool = False
USE_EMA: bool = True
EMA_DECAY: float = 0.999
USE_CLASS_WEIGHTS: bool = True
LABEL_SMOOTHING: float = 0.05
GRAD_CLIP_NORM: float = 1.0

# Probability scaling (post-process) - keep as-is for score consistency.
USE_BIAS: bool = True
K0: float = 2.96
K1: float = 0.14
K3: float = 3.08

SUBMISSION_PATH: str = "submission.csv"
PREDICTIONS_PATH: str = "predictions.csv"


# =========================
# 1) REPRODUCIBILITY + DEVICE
# =========================
def set_global_seed(seed: int) -> None:
    """Seed Python/NumPy/Torch RNGs."""
    pyrandom.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_global_seed(SEED_LIST[0])

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Device: {DEVICE}")

# Prefer reproducibility over speed.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass


# =========================
# 2) DATA LOADING
# =========================
def read_csv_robust(path: str) -> pd.DataFrame:
    """Read CSV and drop an unintended unnamed index column if it exists."""
    df = pd.read_csv(path)
    if len(df.columns) > 0 and str(df.columns[0]).lower().startswith("unnamed"):
        df = df.drop(columns=df.columns[0])
    return df

train_df = read_csv_robust("train.csv")
test_df = read_csv_robust("test.csv")

# Expected: [1793 features] + [label] + [group/person_id]
if train_df.shape[1] < N_FEATURES + 2:
    raise ValueError(f"train.csv has {train_df.shape[1]} columns; expected at least {N_FEATURES + 2}.")

X_train_raw = train_df.iloc[:, :N_FEATURES].to_numpy(dtype=np.float32)
y_train = train_df.iloc[:, -2].to_numpy(dtype=np.int64)
group_ids = train_df.iloc[:, -1].to_numpy()  # Used by GroupKFold.

X_test_raw = test_df.iloc[:, :N_FEATURES].to_numpy(dtype=np.float32)

print(f"Train: {X_train_raw.shape} Test: {X_test_raw.shape} y: {np.unique(y_train)}")

# Stabilize input values (no NaN/Inf, clipped range).
X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
X_test_raw = np.nan_to_num(X_test_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
X_train_raw = np.clip(X_train_raw, -CLIP_VALUE, CLIP_VALUE)
X_test_raw = np.clip(X_test_raw, -CLIP_VALUE, CLIP_VALUE)


# =========================
# 3) MODEL DEFINITIONS
# =========================
class MLPResidual(nn.Module):
    """MLP with LayerNorm + GELU and a small residual block."""
    def __init__(self, in_dim: int, hidden1: int, hidden2: int, dropout: float, num_classes: int = N_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden1)
        self.ln1 = nn.LayerNorm(hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.ln2 = nn.LayerNorm(hidden2)
        self.out = nn.Linear(hidden2, num_classes)

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Sequential(
            nn.Linear(hidden2, hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.ln1(self.fc1(x))))
        x = self.drop(self.act(self.ln2(self.fc2(x))))
        x = x + self.res(x)
        return self.out(x)


class MLPBatchNorm(nn.Module):
    """MLP with BatchNorm + ReLU."""
    def __init__(self, in_dim: int, hidden1: int, hidden2: int, dropout: float, num_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =========================
# 4) SAMPLER + CLASS WEIGHTS
# =========================
def make_weighted_sampler(y_np: np.ndarray, seed: int) -> WeightedRandomSampler:
    """WeightedRandomSampler using inverse class frequency."""
    counts = np.bincount(y_np, minlength=N_CLASSES).astype(np.float32)
    inv_freq = counts.sum() / (counts + 1e-8)
    sample_w = inv_freq[y_np]

    g = torch.Generator()
    g.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.tensor(sample_w, dtype=torch.double),
        num_samples=len(y_np),
        replacement=True,
        generator=g,
    )

def make_class_weights(y_np: np.ndarray) -> torch.Tensor:
    """Inverse-frequency class weights for CrossEntropyLoss."""
    counts = np.bincount(y_np, minlength=N_CLASSES).astype(np.float32)
    counts[counts == 0] = 1.0
    w = counts.sum() / counts
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# =========================
# 5) EMA
# =========================
class EMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=(1.0 - d))

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name])


# =========================
# 6) INFERENCE
# =========================
@torch.no_grad()
def predict_proba(model: nn.Module, X_tensor: torch.Tensor) -> np.ndarray:
    """Return softmax probabilities for X_tensor."""
    model.eval()
    loader = DataLoader(
        TensorDataset(X_tensor),
        batch_size=PRED_BATCH,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    probs = []
    for (xb,) in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        logits = model(xb)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    return np.concatenate(probs, axis=0).astype(np.float32)


# =========================
# 7) POST-PROCESS
# =========================
def renormalize_rows(p: np.ndarray) -> np.ndarray:
    """Ensure each probability row sums to 1."""
    return p / (p.sum(axis=1, keepdims=True) + 1e-12)

def apply_class_bias(p: np.ndarray) -> np.ndarray:
    """Apply fixed class scaling (K0, K1, K3) then renormalize."""
    if not USE_BIAS:
        return p.astype(np.float32)
    p2 = p.copy()
    p2[:, 0] *= float(K0)
    p2[:, 1] *= float(K1)
    p2[:, 3] *= float(K3)
    return renormalize_rows(p2).astype(np.float32)


# =========================
# 8) TRAINING (VERBOSE CONTROL)
# =========================
def train_one_model(
    seed: int,
    tag: str,
    model: nn.Module,
    lr: float,
    weight_decay: float,
    X_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    y_np: np.ndarray,
    epochs: int,
    verbose: bool,
    print_every: int = 5,
) -> nn.Module:
    """Train a model using full settings; optionally print epoch logs."""
    set_global_seed(seed)

    sampler = make_weighted_sampler(y_np, seed=seed)
    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=TRAIN_BATCH,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if USE_CLASS_WEIGHTS:
        cw = make_class_weights(y_np).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTHING)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(loader),
        pct_start=0.25,
        div_factor=25.0,
    )

    ema = EMA(model, EMA_DECAY) if USE_EMA else None
    use_amp = (USE_AMP and DEVICE.type == "cuda")
    scaler_amp = torch.amp.GradScaler("cuda") if use_amp else None

    if verbose:
        print(f"Training {tag} | {epochs} epochs (no val).")

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(xb), yb)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.item())

            if ema is not None:
                ema.update(model)

        if verbose and (ep % print_every == 0):
            print(f"  Epoch {ep}/{epochs} | Loss: {running_loss/len(loader):.4f}")

    if ema is not None:
        ema.apply(model)  # Use EMA weights at inference time.

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return model


# =========================
# 9) CV RUNNER (QUIET EPOCH LOGS)
# =========================
def run_cv(
    splitter,
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    name: str,
) -> float:
    """Compute CV macro-F1 with seed ensemble; keep training logs quiet."""
    fold_scores = []

    split_iter = splitter.split(X_raw, y, groups) if groups is not None else splitter.split(X_raw, y)
    for fold_idx, (tr_idx, va_idx) in enumerate(split_iter, 1):
        print(f"\n[{name}] Fold {fold_idx} | train={len(tr_idx)} valid={len(va_idx)}")

        # Fit scaler only on fold-train to avoid leakage.
        fold_scaler = StandardScaler(with_mean=True, with_std=True)
        X_tr = fold_scaler.fit_transform(X_raw[tr_idx]).astype(np.float32)
        X_va = fold_scaler.transform(X_raw[va_idx]).astype(np.float32)

        y_tr = y[tr_idx].astype(np.int64)
        y_va = y[va_idx].astype(np.int64)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        X_va_t = torch.tensor(X_va, dtype=torch.float32)

        # Model specs are defined locally (same values as before).
        model_a = dict(hidden1=1024, hidden2=512, dropout=0.15, lr=5e-4, weight_decay=1e-4)
        model_b = dict(hidden1=512,  hidden2=256, dropout=0.50, lr=5e-4, weight_decay=1e-3)
        w_a, w_b = 0.95, 0.05

        seed_probs = []
        for seed in SEED_LIST:
            print(f"  -> Seed {seed}")

            net_a = MLPResidual(N_FEATURES, model_a["hidden1"], model_a["hidden2"], model_a["dropout"])
            net_b = MLPBatchNorm(N_FEATURES, model_b["hidden1"], model_b["hidden2"], model_b["dropout"])

            net_a = train_one_model(
                seed=seed,
                tag="MLP_A",
                model=net_a,
                lr=model_a["lr"],
                weight_decay=model_a["weight_decay"],
                X_tensor=X_tr_t,
                y_tensor=y_tr_t,
                y_np=y_tr,
                epochs=CV_EPOCHS,
                verbose=False,  # Quiet during CV.
            )

            net_b = train_one_model(
                seed=seed,
                tag="MLP_B",
                model=net_b,
                lr=model_b["lr"],
                weight_decay=model_b["weight_decay"],
                X_tensor=X_tr_t,
                y_tensor=y_tr_t,
                y_np=y_tr,
                epochs=CV_EPOCHS,
                verbose=False,  # Quiet during CV.
            )

            p_a = predict_proba(net_a, X_va_t)
            p_b = predict_proba(net_b, X_va_t)
            p = (w_a * p_a + w_b * p_b).astype(np.float32)

            if DEVICE.type == "cuda":
                del net_a, net_b
                torch.cuda.empty_cache()

            seed_probs.append(p)

        avg_probs = np.mean(np.stack(seed_probs, axis=0), axis=0).astype(np.float32)
        avg_probs = apply_class_bias(avg_probs)

        preds = avg_probs.argmax(axis=1).astype(int)
        fold_f1 = f1_score(y_va, preds, average="macro")
        fold_scores.append(fold_f1)

        print(f"[{name}] Fold {fold_idx} macroF1={fold_f1:.5f} (mean_so_far={np.mean(fold_scores):.5f})")

    mean_f1 = float(np.mean(fold_scores))
    print(f"\n[{name}] Mean macroF1 over {len(fold_scores)} folds: {mean_f1:.5f}")
    return mean_f1


# =========================
# 10) RUN CV (OPTIONAL)
# =========================
if RUN_CV:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    cv_f1 = run_cv(skf, X_train_raw, y_train, groups=None, name="StratifiedKFold-5")

    gkf = GroupKFold(n_splits=5)
    gcv_f1 = run_cv(gkf, X_train_raw, y_train, groups=group_ids, name="GroupKFold-5")

    print("\n===== SUMMARY =====")
    print(f"5-fold CV macroF1      : {cv_f1:.5f}")
    print(f"5-fold Group CV macroF1: {gcv_f1:.5f}")
    print(f"Average of both        : {(cv_f1 + gcv_f1)/2.0:.5f}")


# =========================
# 11) FINAL FULL-TRAIN + TEST PREDICTION (VERBOSE)
# =========================
# Fit scaler on full train to match the submission behavior.
final_scaler = StandardScaler(with_mean=True, with_std=True)
X_train_scaled = final_scaler.fit_transform(X_train_raw).astype(np.float32)
X_test_scaled = final_scaler.transform(X_test_raw).astype(np.float32)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

# Model specs are defined locally (same values as before).
model_a = dict(hidden1=1024, hidden2=512, dropout=0.15, lr=5e-4, weight_decay=1e-4)
model_b = dict(hidden1=512,  hidden2=256, dropout=0.50, lr=5e-4, weight_decay=1e-3)
w_a, w_b = 0.95, 0.05

def predict_test_probs_for_seed(seed: int) -> np.ndarray:
    """Train both networks on full train and return blended test probabilities."""
    print(f"\n===== MLP FULL TRAIN | SEED {seed} =====")

    net_a = MLPResidual(N_FEATURES, model_a["hidden1"], model_a["hidden2"], model_a["dropout"])
    net_b = MLPBatchNorm(N_FEATURES, model_b["hidden1"], model_b["hidden2"], model_b["dropout"])

    net_a = train_one_model(
        seed=seed,
        tag="MLP_A",
        model=net_a,
        lr=model_a["lr"],
        weight_decay=model_a["weight_decay"],
        X_tensor=X_train_t,
        y_tensor=y_train_t,
        y_np=y_train,
        epochs=FINAL_EPOCHS,
        verbose=True,  # Verbose for final training.
    )

    net_b = train_one_model(
        seed=seed,
        tag="MLP_B",
        model=net_b,
        lr=model_b["lr"],
        weight_decay=model_b["weight_decay"],
        X_tensor=X_train_t,
        y_tensor=y_train_t,
        y_np=y_train,
        epochs=FINAL_EPOCHS,
        verbose=True,  # Verbose for final training.
    )

    p_a = predict_proba(net_a, X_test_t)
    p_b = predict_proba(net_b, X_test_t)
    p = (w_a * p_a + w_b * p_b).astype(np.float32)

    if DEVICE.type == "cuda":
        del net_a, net_b
        torch.cuda.empty_cache()

    return p

all_seed_probs = []
for seed in SEED_LIST:
    all_seed_probs.append(predict_test_probs_for_seed(seed))

avg_test_probs = np.mean(np.stack(all_seed_probs, axis=0), axis=0).astype(np.float32)
final_probs = apply_class_bias(avg_test_probs)

final_preds = final_probs.argmax(axis=1).astype(int)

submission = pd.DataFrame({"ID": np.arange(len(final_preds)), "Predicted": final_preds})
submission.to_csv(SUBMISSION_PATH, index=False)
submission.to_csv(PREDICTIONS_PATH, index=False)

pred_dist = dict(zip(*np.unique(final_preds, return_counts=True)))
print(f"\n✅ Saved: {SUBMISSION_PATH} | shape: {submission.shape}")
print(f"✅ Saved: {PREDICTIONS_PATH} | shape: {submission.shape}")
print("Prediction distribution:", pred_dist)

# Submission format checks (Kaggle-friendly).
assert list(submission.columns) == ["ID", "Predicted"]
assert submission.shape == (10656, 2)
assert (submission["ID"].values == np.arange(10656)).all()
assert set(submission["Predicted"].unique()).issubset({0, 1, 2, 3})
print("✅ Submission format OK")
