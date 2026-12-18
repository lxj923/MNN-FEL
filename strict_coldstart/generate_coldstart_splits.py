"""Generate or verify the frozen 5-fold cold-start protein splits and 1:1 fixed negatives.

Partitioning protocol (seed = 20261215):
- 4,283 proteins are randomly partitioned into 5 outer test folds (857/857/857/856/856).
- In each fold, 15% of the remaining proteins (514 proteins) are reserved for cold-start validation.
- Remaining proteins with at least one positive training edge form `Known`.
- Unordered pairs (p_i < p_j) are partitioned into:
    * `train`: Known-Known (training graph & supervised training)
    * `vT2`  : Known-Val   (validation Task 2)
    * `vT3`  : Val-Val     (validation Task 3)
    * `T2`   : Known-Test  (sealed test Task 2)
    * `T3`   : Test-Test   (sealed test Task 3)
  Each subset samples negatives 1:1 without replacement from its eligible unordered negative pool.
"""

from pathlib import Path
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from protocol import (
    ALPHAS,
    BATCH,
    ColdModel,
    DATA,
    EPOCHS,
    K,
    LR,
    MEAN_SHARE,
    MIN_SIMILARITY,
    N_FOLDS,
    PERM_BASE_SEED,
    POWER,
    REPEATS,
    SEED,
    STRICT,
    TASKS,
    TEMPERATURE,
    WD,
    bidirectional,
    both_scores,
    compute_binary_metrics,
    derangements,
    esm_vectors,
    inputs,
    local_pairs,
    replacements,
    save_json,
    set_seed,
    sha,
    tables,
)

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "splits"
MODEL = ROOT / "models"
RES = ROOT / "results"
LOG = ROOT / "logs"

MET = ["ACC", "AUC", "AUPR", "MCC", "PRE", "REC", "PositiveRate"]
STRATEGIES = ["Zero", "Mean", "Permuted", "PermutedUnit", "Unit", "Matched"]

torch.set_num_threads(4)


def ensure_runtime_dirs() -> None:
    for folder in (SPLIT, MODEL, RES, LOG):
        folder.mkdir(parents=True, exist_ok=True)


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def getfold(i: int, test: bool = False):
    """Load fold `i` split archive; outer test IDs and T2/T3 pairs are hidden unless `test=True`."""
    with np.load(SPLIT / f"{i}.npz") as db:
        return {k: db[k] for k in db.files if test or k not in ("test", "T2", "T3")}


def plan(overwrite: bool = False):
    """Deterministically construct (or verify against disk) all 5 cold-start fold archives."""
    SPLIT.mkdir(parents=True, exist_ok=True)
    ids, edges = tables()
    n = len(ids)
    groups = np.array_split(np.random.default_rng(SEED).permutation(n), N_FOLDS)
    rows = []

    for i, g in enumerate(groups):
        # Outer ~20% test proteins; 15% of remaining proteins dedicated to cold-start validation.
        rng = np.random.default_rng(SEED + 101 + i)
        test = np.sort(g)
        others = np.setdiff1d(np.arange(n), test)
        val = np.sort(rng.choice(others, size=round(0.15 * len(others)), replace=False))
        allowed = np.setdiff1d(others, val)

        def count(pool):
            return np.isin(edges[:, :2], pool).sum(1)

        positive = edges[:, 2] == 1
        known = np.unique(edges[(count(allowed) == 2) & positive, :2])
        k_cnt = count(known)

        def balanced(mask):
            p = edges[mask & positive]
            neg = edges[mask & ~positive]
            assert 0 < len(p) <= len(neg)
            return rng.permutation(np.vstack([p, rng.permutation(neg)[: len(p)]]))

        blocks = {"train": balanced(k_cnt == 2)}
        for prefix, held in [("v", val), ("", test)]:
            c_cnt = count(held)
            blocks[prefix + "T2"] = balanced((k_cnt == 1) & (c_cnt == 1))
            blocks[prefix + "T3"] = balanced(c_cnt == 2)

        # Zero-leakage & 1:1 balance invariants
        allpairs = np.vstack(list(blocks.values()))
        assert np.all(allpairs[:, 0] < allpairs[:, 1])
        assert len(np.unique(allpairs[:, :2], axis=0)) == len(allpairs)
        assert np.array_equal(known, np.unique(blocks["train"][blocks["train"][:, 2] == 1, :2]))
        assert not np.intersect1d(known, val).size
        assert not np.intersect1d(known, test).size
        assert not np.intersect1d(val, test).size

        for name, z in blocks.items():
            assert len(z) == 2 * int(z[:, 2].sum())
            ids2 = z[:, :2]
            for pool, num in [
                (known, 2 if name == "train" else int(name[-1] == "2")),
                (val, {"vT2": 1, "vT3": 2}.get(name, 0)),
                (test, {"T2": 1, "T3": 2}.get(name, 0)),
            ]:
                assert (np.isin(ids2, pool).sum(1) == num).all()

        arr = dict(known=known, val=val, test=test, **blocks)
        p = SPLIT / f"{i}.npz"
        if p.exists() and not overwrite:
            stored = getfold(i, True)
            assert set(stored.keys()) == set(arr.keys()), f"Key mismatch in {p}"
            assert all(np.array_equal(stored[k], v) for k, v in arr.items()), f"Array mismatch in {p}"
        else:
            np.savez_compressed(p, **arr)

        rows.append(
            dict(
                fold=i,
                **{k: len(v) for k, v in arr.items()},
                excluded=len(allowed) - len(known),
                sha=sha(p),
            )
        )
    return rows


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    assert (
        len(y) == len(p)
        and p.ndim == 1
        and np.isfinite(p).all()
        and p.min() >= 0.0
        and p.max() <= 1.0
    )
    return dict(**compute_binary_metrics(y, p), PositiveRate=float((p >= 0.5).mean()))


def measure(parts: dict, scores: dict, val: bool = False) -> dict:
    return {t: metrics(parts[("v" if val else "") + t][:, 2], scores[t]) for t in TASKS}


def objective(parts: dict, scores: dict) -> float:
    d = measure(parts, scores, True)
    return float(np.mean([d[t]["AUPR"] for t in TASKS]))


def save_scores(name: str, i: int, preds: dict, meta: dict, val: bool = False) -> None:
    folder = RES / name
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f'{i}{"_val" if val else ""}.npz'
    np.savez_compressed(p, **preds)
    save_json(
        p.with_suffix(".json"),
        dict(**meta, split_sha=sha(SPLIT / f"{i}.npz"), prediction_sha=sha(p)),
    )


def save_pt(path: Path, net: torch.nn.Module, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=net.state_dict(), **meta), tmp)
    os.replace(tmp, path)


def contract(overwrite: bool = False) -> dict:
    return dict(
        seed=SEED,
        permutation_base_seed=PERM_BASE_SEED,
        folds=N_FOLDS,
        protein_val_share_of_remaining=0.15,
        min_selection="earliest tie",
        criterion="macro validation AUPR (T2 + T3)/2 where checkpoint selection applies",
        train_epochs=EPOCHS,
        batch_size=BATCH,
        lr=LR,
        weight_decay=WD,
        alpha=1.0,
        validation_grid=ALPHAS,
        threshold=0.5,
        balance="1:1",
        strategies=STRATEGIES,
        repeats=REPEATS,
        top_k=K,
        min_similarity=MIN_SIMILARITY,
        temperature=TEMPERATURE,
        power=POWER,
        mean_share=MEAN_SHARE,
        paired_average=True,
        split_files=plan(overwrite=overwrite),
    )


def verify_contract() -> dict:
    """Verify protocol parameters and per-fold split arrays against `frozen.json`."""
    frozen_path = ROOT / "frozen.json"
    expected = contract(overwrite=False)
    if not frozen_path.is_file():
        save_json(frozen_path, expected)
        return expected

    cfg = json.loads(frozen_path.read_text(encoding="utf-8"))
    param_keys = [k for k in expected if k != "split_files"]
    for k in param_keys:
        assert cfg.get(k) == expected[k], f"Protocol parameter mismatch for {k}: {cfg.get(k)} != {expected[k]}"

    assert len(cfg["split_files"]) == len(expected["split_files"]) == N_FOLDS
    count_keys = ["fold", "known", "val", "test", "train", "vT2", "vT3", "T2", "T3", "excluded"]
    for got_row, exp_row in zip(cfg["split_files"], expected["split_files"]):
        for ck in count_keys:
            assert got_row[ck] == exp_row[ck], f"Fold {exp_row['fold']} {ck} mismatch"
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify cold-start Task 2 & 3 splits.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate splits/0.npz..4.npz, counts.csv, and frozen.json from scratch.",
    )
    args = parser.parse_args()

    if args.overwrite:
        cfg = contract(overwrite=True)
        save_json(ROOT / "frozen.json", cfg)
    else:
        cfg = verify_contract()

    counts_df = pd.DataFrame(cfg["split_files"])
    if args.overwrite or not (SPLIT / "counts.csv").is_file():
        counts_df.to_csv(SPLIT / "counts.csv", index=False)

    log("Verified cold-start 5-fold splits and 1:1 fixed negative pairs (zero leakage):")
    print(counts_df.drop(columns="sha").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
