"""Train an optional 1D Character-Level CNN directly on raw URL strings (PyTorch).

Uses the exact same leak-free train.csv / test.csv splits as the tabular models
so metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, latency) are directly comparable.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
MAX_LEN = 160
CHAR_VOCAB = list("abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%")
CHAR_TO_IDX = {ch: i + 2 for i, ch in enumerate(CHAR_VOCAB)}  # 0=PAD, 1=UNK
VOCAB_SIZE = len(CHAR_VOCAB) + 2

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def encode_urls(urls: list[str], max_len: int = MAX_LEN) -> np.ndarray:
    """Convert raw URL strings to fixed-length integer token sequences."""
    arr = np.zeros((len(urls), max_len), dtype=np.int64)
    for row_i, u in enumerate(urls):
        s = str(u).strip().lower()[:max_len]
        for col_i, ch in enumerate(s):
            arr[row_i, col_i] = CHAR_TO_IDX.get(ch, 1)
    return arr


class CharCNN(nn.Module):
    """Multi-scale 1D Character-Level CNN for raw URL classification."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, embed_dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(embed_dim, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, 64, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, 32, kernel_size=7, padding=3)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.30)
        self.fc1 = nn.Linear(64 + 64 + 32, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)  # (B, E, L)
        c3 = self.relu(self.conv3(e)).max(dim=2).values
        c5 = self.relu(self.conv5(e)).max(dim=2).values
        c7 = self.relu(self.conv7(e)).max(dim=2).values
        h = torch.cat([c3, c5, c7], dim=1)
        h = self.dropout(self.relu(self.fc1(h)))
        return self.fc2(h).squeeze(1)


def predict_char_cnn_probs(model: CharCNN, urls: list[str], batch_size: int = 512) -> np.ndarray:
    """Return phishing probabilities for a list of raw URLs."""
    model.eval()
    X_enc = encode_urls(urls)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_enc), batch_size):
            xb = torch.from_numpy(X_enc[i : i + batch_size])
            logits = model(xb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)


def main(epochs: int = 7, batch_size: int = 256, lr: float = 2e-3) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train = encode_urls(train_df["url"].tolist())
    y_train = train_df["label"].to_numpy(dtype=np.float32)
    X_test = encode_urls(test_df["url"].tolist())
    y_test = test_df["label"].to_numpy(dtype=int)

    pos_weight_val = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = CharCNN()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    print(f"Training 1D Char-CNN on {len(X_train):,} raw URLs for {epochs} epochs...")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        print(f"  Epoch {ep}/{epochs} — loss: {total_loss / len(X_train):.4f}")

    t0 = time.perf_counter()
    probs = predict_char_cnn_probs(model, test_df["url"].tolist())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    row = {
        "model": "Char-CNN (Deep Learning, Raw URLs)",
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "latency_ms_per_1k": float(elapsed_ms / max(len(y_test), 1) * 1000.0),
        "cv_f1_mean": np.nan,
    }
    print("Char-CNN Test Metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "char_cnn.pt")
    with open(MODELS_DIR / "char_cnn_meta.json", "w", encoding="utf-8") as f:
        json.dump({"vocab_size": VOCAB_SIZE, "max_len": MAX_LEN, "metrics": row}, f, indent=2)

    # Update model_comparison.csv and metrics_summary.json idempotently
    comp_path = REPORTS_DIR / "model_comparison.csv"
    comp_df = pd.read_csv(comp_path)
    comp_df = comp_df[comp_df["model"] != row["model"]]
    comp_df = pd.concat([comp_df, pd.DataFrame([row])], ignore_index=True)
    comp_df.to_csv(comp_path, index=False)

    summary_path = REPORTS_DIR / "metrics_summary.json"
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    summary["models"] = [m for m in summary["models"] if m["model"] != row["model"]] + [row]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Saved Char-CNN artifact and updated benchmark tables.")


if __name__ == "__main__":
    main()
