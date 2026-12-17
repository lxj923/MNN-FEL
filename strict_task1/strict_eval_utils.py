"""Shared dataset loading, strict KG2 construction, training/validation loop, and statistics."""

from copy import deepcopy
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn


METRIC_NAMES = ["ACC", "REC", "PRE", "AUC", "AUPR", "MCC"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _encode_kg_dataframe(df: pd.DataFrame, protein_map: dict) -> np.ndarray:
    sub = df.iloc[:, :3].copy()
    entity_map = {}
    for ent in sub.iloc[:, 1].tolist():
        if ent not in entity_map:
            entity_map[ent] = len(entity_map)

    rel_map = {}
    for rel in sub.iloc[:, 2].tolist():
        if rel not in rel_map:
            rel_map[rel] = len(rel_map)

    p_ids = sub.iloc[:, 0].map(protein_map).to_numpy(dtype=np.int64)
    e_ids = sub.iloc[:, 1].map(entity_map).to_numpy(dtype=np.int64)
    r_ids = sub.iloc[:, 2].map(rel_map).to_numpy(dtype=np.int64)
    return np.stack([p_ids, e_ids, r_ids], axis=1)


def load_shared_datasets(
    data_dir: Path, device: torch.device
) -> Dict[str, object]:
    protein_df = pd.read_csv(data_dir / "ProteinNumber.csv")
    protein_map = dict(zip(protein_df.iloc[:, 0].tolist(), protein_df.iloc[:, 1].tolist()))
    num_proteins = len(protein_df)

    kg1_df = pd.read_csv(data_dir / "KnowledgeGraph.csv")
    kg1_arr = _encode_kg_dataframe(kg1_df, protein_map)
    kg1_tensor = torch.tensor(kg1_arr, dtype=torch.long, device=device)

    ppi_df = pd.read_csv(data_dir / "event_encode.csv")

    go_df = pd.read_csv(data_dir / "Protein_Go.csv")
    go_matrices = []
    for cat in ("BP", "MF", "CC"):
        cat_df = go_df[go_df["GO_Category"] == cat]
        arr = _encode_kg_dataframe(cat_df, protein_map)
        n_terms = int(arr[:, 1].max()) + 1
        mat = torch.zeros((num_proteins, n_terms), dtype=torch.float32, device=device)
        mat[arr[:, 0], arr[:, 1]] = 1.0
        go_matrices.append(mat)

    esm_tensor = torch.load(
        data_dir / "esm_token_embeddings512-640.pt",
        map_location="cpu",
        weights_only=False,
    )

    return {
        "num_proteins": num_proteins,
        "kg1": kg1_tensor,
        "ppi_df": ppi_df,
        "go_matrices": tuple(go_matrices),
        "esm_embeddings": esm_tensor,
    }


def load_strict_splits(split_path: Path) -> Dict[str, np.ndarray]:
    data = np.load(split_path)
    return {k: data[k] for k in data.files}


def build_train_kg2_and_tensors(
    ppi_df: pd.DataFrame,
    train_idx: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pairs_tr = ppi_df.iloc[train_idx, :2].to_numpy(dtype=np.int64)
    labels_tr = ppi_df.iloc[train_idx, 2].to_numpy(dtype=np.int64)

    pairs_rev = pairs_tr[:, [1, 0]]
    x_aug = np.concatenate([pairs_tr, pairs_rev], axis=0)
    y_aug = np.concatenate([labels_tr, labels_tr], axis=0)

    kg2_arr = np.column_stack([x_aug, y_aug])
    kg2_tensor = torch.tensor(kg2_arr, dtype=torch.long, device=device)
    x_train_tensor = torch.tensor(x_aug, dtype=torch.long)
    y_train_tensor = torch.tensor(y_aug, dtype=torch.float32).unsqueeze(1)
    return x_train_tensor, y_train_tensor, kg2_tensor


def get_pair_tensors(
    ppi_df: pd.DataFrame,
    indices: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pairs = ppi_df.iloc[indices, :2].to_numpy(dtype=np.int64)
    labels = ppi_df.iloc[indices, 2].to_numpy(dtype=np.int64)
    return (
        torch.tensor(pairs, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.float32, device=device),
    )


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_true_1d = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_prob_1d = np.asarray(y_prob).reshape(-1).astype(np.float64)
    y_pred_1d = (y_prob_1d >= 0.5).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true_1d, y_pred_1d, labels=[0, 1]).ravel()
    acc = (tn + tp) / max(tn + fp + fn + tp, 1)
    rec = tp / max(tp + fn, 1e-12)
    pre = tp / max(tp + fp, 1e-12)
    auc_val = float(metrics.roc_auc_score(y_true_1d, y_prob_1d))
    precision, recall, _ = metrics.precision_recall_curve(y_true_1d, y_prob_1d)
    aupr_val = float(metrics.auc(recall, precision))
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (tp * tn - fp * fn) / max(denom, 1e-12)

    return {
        "ACC": float(acc),
        "REC": float(rec),
        "PRE": float(pre),
        "AUC": auc_val,
        "AUPR": aupr_val,
        "MCC": float(mcc),
    }


def summarize_5fold_metrics(fold_metrics_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    n = len(fold_metrics_list)
    summary = {}
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    for m in METRIC_NAMES:
        vals = np.array([row[m] for row in fold_metrics_list], dtype=np.float64)
        mean_v = float(vals.mean())
        std_v = float(vals.std(ddof=1)) if n > 1 else 0.0
        ci_half = t_crit * std_v / math.sqrt(n) if n > 1 else 0.0
        summary[m] = {
            "mean": mean_v,
            "std": std_v,
            "ci95_half": ci_half,
            "ci95_low": mean_v - ci_half,
            "ci95_high": mean_v + ci_half,
        }
    return summary


def train_and_validate_fold(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 40,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 8192,
    device: torch.device = torch.device("cuda"),
    selection_metric: str = "ACC",
    eval_test: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    patience: int = 0,
    verbose: bool = True,
    return_probs: bool = False,
) -> Dict[str, object]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCELoss()

    x_train_dev = x_train.to(device)
    y_train_dev = y_train.to(device)
    n_train = x_train_dev.size(0)

    x_val = x_val.to(device)
    y_val_np = y_val.detach().cpu().numpy().reshape(-1)

    best_score = -1.0
    best_epoch = 0
    best_val_metrics = None
    best_state_dict = None
    best_val_prob = None
    val_history = []
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        correct = 0
        total = 0
        running_loss = 0.0

        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train_dev[idx]
            by = y_train_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            y_hat = model(bx)
            loss = loss_fn(y_hat, by)
            loss.backward()
            optimizer.step()

            preds = (y_hat.detach() >= 0.5).to(by.dtype)
            correct += int((preds == by).sum().item())
            total += int(by.numel())
            running_loss += float(loss.item()) * int(by.size(0))

        train_acc = correct / max(total, 1)
        train_loss = running_loss / max(total, 1)

        model.eval()
        with torch.no_grad():
            val_prob = model(x_val).detach().cpu().numpy().reshape(-1)
        val_metrics = compute_binary_metrics(y_val_np, val_prob)
        val_history.append({"epoch": epoch, "train_acc": train_acc, "train_loss": train_loss, **val_metrics})

        score = val_metrics[selection_metric]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            best_state_dict = deepcopy(model.state_dict())
            best_val_prob = val_prob.copy()
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
                f"val_ACC={val_metrics['ACC']:.4f} val_AUC={val_metrics['AUC']:.4f} "
                f"val_AUPR={val_metrics['AUPR']:.4f} val_MCC={val_metrics['MCC']:.4f}",
                flush=True,
            )

        if patience > 0 and no_improve_epochs >= patience:
            if verbose:
                print(
                    f"  Early stopping at epoch {epoch:02d} "
                    f"(no {selection_metric} improvement for {patience} epochs; best_epoch={best_epoch}).",
                    flush=True,
                )
            break

    result = {
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "val_history": val_history,
        "test_metrics": None,
    }

    if eval_test is not None and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.eval()
        x_test, y_test = eval_test
        x_test = x_test.to(device)
        y_test_np = y_test.detach().cpu().numpy().reshape(-1)
        with torch.no_grad():
            test_prob = model(x_test).detach().cpu().numpy().reshape(-1)
        result["test_metrics"] = compute_binary_metrics(y_test_np, test_prob)
        if return_probs:
            result["test_prob"] = test_prob
            result["best_val_prob"] = best_val_prob

    return result
