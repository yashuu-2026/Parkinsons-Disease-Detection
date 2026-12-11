import json
import os
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from transformer_model import ParkinsonTransformer

DATA_DIR = Path("data_processed")
MODELS_DIR = Path("models")
EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def fit_and_scale(X_train, masks_train, X_eval=None, masks_eval=None):
    """Fit StandardScaler on non-padded training frames and zero out padded positions."""
    scaler = StandardScaler()
    valid_train = X_train[~masks_train]
    scaler.fit(valid_train)

    n_train, seq_len, n_dim = X_train.shape
    X_train_scaled = scaler.transform(X_train.reshape(-1, n_dim)).reshape(
        n_train, seq_len, n_dim
    )
    X_train_scaled[masks_train] = 0.0

    if X_eval is None:
        return scaler, X_train_scaled.astype(np.float32)

    n_eval = X_eval.shape[0]
    X_eval_scaled = scaler.transform(X_eval.reshape(-1, n_dim)).reshape(
        n_eval, seq_len, n_dim
    )
    X_eval_scaled[masks_eval] = 0.0
    return scaler, X_train_scaled.astype(np.float32), X_eval_scaled.astype(np.float32)


def train_single_model(X_train, masks_train, y_train, input_dim, epochs=EPOCHS, device="cpu"):
    """Train a ParkinsonTransformer instance and return it in eval mode."""
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=y_train
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(masks_train, dtype=torch.bool),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ParkinsonTransformer(input_dim=input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_mask, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_mask = batch_mask.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x, padding_mask=batch_mask)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

    model.eval()
    return model, total_loss / max(len(loader), 1)


@torch.no_grad()
def predict_probs(model, X_data, masks_data, device="cpu"):
    """Compute class-1 (Parkinson's) probabilities for each window."""
    dataset = TensorDataset(
        torch.tensor(X_data, dtype=torch.float32),
        torch.tensor(masks_data, dtype=torch.bool),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    probs = []
    for batch_x, batch_mask in loader:
        logits = model(batch_x.to(device), padding_mask=batch_mask.to(device))
        p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
    }


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X = np.load(DATA_DIR / "X.npy")
    masks = np.load(DATA_DIR / "masks.npy")
    y = np.load(DATA_DIR / "y.npy")
    groups = np.load(DATA_DIR / "groups.npy")

    input_dim = X.shape[-1]
    print(f"Loaded dataset: X={X.shape}, y={y.shape}, participants={len(np.unique(groups))}, device={device}", flush=True)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(y), dtype=np.float32)

    print("\nRunning 5-fold StratifiedGroupKFold cross-validation...", flush=True)
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), start=1):
        _, X_tr_scaled, X_va_scaled = fit_and_scale(
            X[train_idx], masks[train_idx], X[val_idx], masks[val_idx]
        )
        fold_model, last_loss = train_single_model(
            X_tr_scaled, masks[train_idx], y[train_idx], input_dim=input_dim, device=device
        )
        val_probs = predict_probs(fold_model, X_va_scaled, masks[val_idx], device=device)
        oof_probs[val_idx] = val_probs

        fold_metrics = compute_metrics(y[val_idx], val_probs)
        val_participants = len(np.unique(groups[val_idx]))
        print(
            f"Fold {fold} ({val_participants} participants, {len(val_idx)} windows) | "
            f"Loss: {last_loss:.4f} | Acc: {fold_metrics['accuracy']:.4f} | "
            f"F1: {fold_metrics['f1']:.4f} | AUC: {fold_metrics['roc_auc']:.4f}",
            flush=True,
        )

    window_metrics = compute_metrics(y, oof_probs)
    print("\n=== OUT-OF-FOLD WINDOW-LEVEL METRICS ===")
    for k, v in window_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Participant-level aggregation (mean probability across each speaker's windows)
    unique_pids = np.unique(groups)
    pid_true = []
    pid_probs = []
    for pid in unique_pids:
        idx = groups == pid
        pid_true.append(int(y[idx][0]))
        pid_probs.append(float(np.mean(oof_probs[idx])))
    pid_true = np.array(pid_true)
    pid_probs = np.array(pid_probs)
    pid_preds = (pid_probs >= 0.5).astype(int)

    participant_metrics = compute_metrics(pid_true, pid_probs)
    print("\n=== OUT-OF-FOLD PARTICIPANT-LEVEL METRICS ===")
    for k, v in participant_metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nParticipant-level Classification Report:")
    print(classification_report(pid_true, pid_preds, target_names=["Healthy", "Parkinson's"]))

    # Train final model on full dataset for deployment
    print("Training final Transformer model on full dataset...")
    full_scaler, X_full_scaled = fit_and_scale(X, masks)
    final_model, final_loss = train_single_model(
        X_full_scaled, masks, y, input_dim=input_dim, device=device
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_scaler, MODELS_DIR / "transformer_scaler.joblib")
    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "model_config": {
            "input_dim": int(input_dim),
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "dropout": 0.3,
        },
        "window_frames": int(X.shape[1]),
        "cv_window_metrics": window_metrics,
        "cv_participant_metrics": participant_metrics,
    }
    torch.save(checkpoint, MODELS_DIR / "transformer_model.pth")

    with open(MODELS_DIR / "transformer_metrics.json", "w") as f:
        json.dump(
            {
                "final_train_loss": float(final_loss),
                "cv_window_metrics": window_metrics,
                "cv_participant_metrics": participant_metrics,
            },
            f,
            indent=2,
        )

    print(f"Saved model to {MODELS_DIR / 'transformer_model.pth'} and scaler to {MODELS_DIR / 'transformer_scaler.joblib'}")


if __name__ == "__main__":
    main()
