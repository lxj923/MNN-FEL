"""Generate and verify strict unordered-pair-grouped 5-fold Train/Val/Test splits.

Protocol:
- Unordered key: (min(p_i, p_j), max(p_i, p_j)) for every directed record.
- Outer 5-fold split via StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
  -> ~80% train+val, ~20% held-out test.
- Inner validation split per fold via StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=42+fold)
  -> fold 0 (~10% of total) as validation, remaining 7/8 (~70% of total) as training.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_unordered_keys(df: pd.DataFrame) -> np.ndarray:
    p1 = df.iloc[:, 0].to_numpy(dtype=np.int64)
    p2 = df.iloc[:, 1].to_numpy(dtype=np.int64)
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    return np.stack([lo, hi], axis=1)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = (base_dir.parent / "data") if (base_dir.parent / "data").exists() else (base_dir.parent / "CodeAndDataSets" / "dataset")
    data_path = data_dir / "event_encode.csv"
    out_dir = base_dir / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    n_total = len(df)
    labels = df.iloc[:, 2].to_numpy(dtype=np.int64)
    keys_arr = make_unordered_keys(df)
    key_tuples = [tuple(row) for row in keys_arr.tolist()]

    # Map each unique unordered key to an integer group ID
    unique_keys = {}
    groups = np.empty(n_total, dtype=np.int64)
    for idx, k in enumerate(key_tuples):
        gid = unique_keys.get(k)
        if gid is None:
            gid = len(unique_keys)
            unique_keys[k] = gid
        groups[idx] = gid

    all_indices = np.arange(n_total, dtype=np.int64)
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    npz_payload = {}
    fold_summaries = []

    for fold, (train_val_idx, test_idx) in enumerate(outer_sgkf.split(all_indices, labels, groups)):
        inner_sgkf = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=42 + fold)
        inner_splits = list(inner_sgkf.split(train_val_idx, labels[train_val_idx], groups[train_val_idx]))
        inner_train_pos, inner_val_pos = inner_splits[0]

        train_idx = np.sort(train_val_idx[inner_train_pos])
        val_idx = np.sort(train_val_idx[inner_val_pos])
        test_idx = np.sort(test_idx)

        # Mandatory assertion 1: pairwise disjoint & complete partition
        set_tr, set_va, set_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
        assert len(set_tr & set_va) == 0, f"Fold {fold}: train/val index overlap"
        assert len(set_tr & set_te) == 0, f"Fold {fold}: train/test index overlap"
        assert len(set_va & set_te) == 0, f"Fold {fold}: val/test index overlap"
        assert len(set_tr) + len(set_va) + len(set_te) == n_total, f"Fold {fold}: incomplete partition"

        # Mandatory assertion 2: zero unordered-key leakage across splits
        keys_tr = {key_tuples[i] for i in train_idx}
        keys_va = {key_tuples[i] for i in val_idx}
        keys_te = {key_tuples[i] for i in test_idx}
        assert len(keys_tr & keys_va) == 0, f"Fold {fold}: train/val unordered key leakage"
        assert len(keys_tr & keys_te) == 0, f"Fold {fold}: train/test unordered key leakage"
        assert len(keys_va & keys_te) == 0, f"Fold {fold}: val/test unordered key leakage"

        # Mandatory assertion 3: balanced positive ratio in [0.49, 0.51]
        pos_tr = float(labels[train_idx].mean())
        pos_va = float(labels[val_idx].mean())
        pos_te = float(labels[test_idx].mean())
        assert 0.49 <= pos_tr <= 0.51, f"Fold {fold}: train pos ratio {pos_tr:.4f} out of [0.49, 0.51]"
        assert 0.49 <= pos_va <= 0.51, f"Fold {fold}: val pos ratio {pos_va:.4f} out of [0.49, 0.51]"
        assert 0.49 <= pos_te <= 0.51, f"Fold {fold}: test pos ratio {pos_te:.4f} out of [0.49, 0.51]"

        npz_payload[f"fold_{fold}_train"] = train_idx
        npz_payload[f"fold_{fold}_val"] = val_idx
        npz_payload[f"fold_{fold}_test"] = test_idx

        fold_summaries.append({
            "fold": fold,
            "train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "test_count": int(len(test_idx)),
            "train_pos_ratio": round(pos_tr, 6),
            "val_pos_ratio": round(pos_va, 6),
            "test_pos_ratio": round(pos_te, 6),
            "train_unique_keys": int(len(keys_tr)),
            "val_unique_keys": int(len(keys_va)),
            "test_unique_keys": int(len(keys_te)),
            "zero_key_overlap_verified": True,
        })

    npz_path = out_dir / "strict_5fold_seed42.npz"
    np.savez(npz_path, **npz_payload)

    summary = {
        "source_csv": data_path.relative_to(base_dir.parent).as_posix(),
        "total_records": int(n_total),
        "total_unique_unordered_keys": int(len(unique_keys)),
        "outer_seed": 42,
        "folds": fold_summaries,
        "all_assertions_passed": True,
    }
    summary_path = out_dir / "strict_5fold_seed42_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved strict splits to: {npz_path}")
    print(f"Saved summary to: {summary_path}")
    for fs in fold_summaries:
        print(
            f"Fold {fs['fold']}: train={fs['train_count']} ({fs['train_pos_ratio']:.4f}), "
            f"val={fs['val_count']} ({fs['val_pos_ratio']:.4f}), "
            f"test={fs['test_count']} ({fs['test_pos_ratio']:.4f}), "
            f"keys=(tr:{fs['train_unique_keys']}, va:{fs['val_unique_keys']}, te:{fs['test_unique_keys']})"
        )


if __name__ == "__main__":
    main()
