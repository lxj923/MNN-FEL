"""Train and evaluate MNN-FEL on cold-start Tasks 2 & 3 with substitution inference controls.

Stages:
  - `train`: 5-fold cold-start training on Known-Known pairs only (40 epochs, batch size 8192,
             Adam lr=5e-4, wd=1e-4); selects earliest epoch maximizing macro validation AUPR
             across vT2 and vT3 at fixed scale multiplier alpha = 1.0.
  - `sweep`: evaluates selected checkpoints on held-out validation splits (`vT2`, `vT3`) across
             `Unit` and alpha in {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}.
  - `test` : evaluates selected checkpoints once on sealed test splits (`T2`, `T3`) under
             `Matched` (alpha = 1.0) and five paired inference controls (`Unit`, `Zero`, `Mean`,
             `Permuted` x20, `PermutedUnit` x20), holding checkpoints and graph samples fixed.
  - `all`  : runs `train` -> `sweep` -> `test` sequentially across all requested folds.
"""

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from generate_coldstart_splits import (
    ALPHAS,
    BATCH,
    ColdModel,
    EPOCHS,
    LOG,
    LR,
    MODEL,
    N_FOLDS,
    RES,
    ROOT,
    SEED,
    SPLIT,
    TASKS,
    WD,
    bidirectional,
    both_scores,
    derangements,
    ensure_runtime_dirs,
    esm_vectors,
    getfold,
    inputs,
    local_pairs,
    log,
    objective,
    replacements,
    save_json,
    save_pt,
    save_scores,
    set_seed,
    sha,
    tables,
    verify_contract,
)


def build(data, parts, device: torch.device) -> ColdModel:
    return ColdModel(data, parts, device, chunk=256, gpu_cache=4096)


@torch.no_grad()
def scorer(model: ColdModel, parts: dict, pooled: torch.Tensor, held: str, chunks, i: int, device: torch.device):
    """Precompute fixed node encodings and return a fast pair-scoring closure for `held` ('val' or 'test')."""
    model.eval()
    known = parts["known"]
    val = held == "val"
    new = parts[held]

    # Hold stochastic GAT neighborhood draws fixed across validation selection, controls, and test.
    cuda_devs = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devs):
        torch.manual_seed(SEED + 2000 + i)
        pan, ppi, go = model.pan(), model.ppi(), model.go()
        seq = pan.new_zeros((len(pan), model.cfg.seq_dim))
        seq[known] = model.sequences(model.chunks)
        seq[new] = model.sequences(chunks)

    choice, ix, wt = replacements(pooled, known, new, ppi)
    mean_l2 = float(ppi.norm(dim=1).mean())
    assert mean_l2 > 0.0 and np.isfinite(mean_l2)

    graph = ppi.new_zeros((len(pan), ppi.shape[1]))
    graph[known] = ppi
    pairs = {
        t: torch.as_tensor(parts[("v" if val else "") + t][:, :2], dtype=torch.long, device=device)
        for t in TASKS
    }

    @torch.no_grad()
    def score(emb: torch.Tensor):
        graph[new] = emb
        assert torch.equal(graph[known], ppi)
        return {
            t: both_scores(model.fusion, (pan, graph, seq, go), pair).cpu().numpy()
            for t, pair in pairs.items()
        }

    return score, choice, mean_l2, dict(new=new, neighbors=known[ix.numpy()], weights=wt.numpy())


def train_fold(data, pool: torch.Tensor, i: int, device: torch.device, epochs: int = EPOCHS) -> None:
    """Train MNN-FEL on fold `i` with zero access to outer test proteins or test pairs."""
    parts = getfold(i, test=False)
    seed = SEED + i
    set_seed(seed)
    start = time.monotonic()

    model = build(data, parts, device)
    chunks = model.make_chunks(data[2], parts["val"], 1024)
    arr = bidirectional(local_pairs(parts["train"], parts["known"], len(data[2])))
    x = torch.as_tensor(arr[:, :2], dtype=torch.long, device=device)
    y = torch.as_tensor(arr[:, 2], dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

    best = -1.0
    best_ep = 0
    cp = MODEL / f"MNN_{i}.pt"
    hist = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        for sel in torch.randperm(len(y), device=device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy(model(x[sel]), y[sel])
            loss.backward()
            opt.step()
            loss_total += float(loss.detach()) * len(sel)

        score, c, norm, _ = scorer(model, parts, pool, "val", chunks, i, device)
        quality = objective(parts, score(c["Full"] * norm))
        del score, c

        if quality > best:
            best = quality
            best_ep = epoch
            save_pt(cp, model, fold=i, epoch=epoch, criterion=quality, split=sha(SPLIT / f"{i}.npz"))

        hist.append(
            dict(
                epoch=epoch,
                train_bce=loss_total / len(y),
                val_aupr=quality,
                scale=norm,
            )
        )
        pd.DataFrame(hist).to_csv(LOG / f"MNN_{i}.csv", index=False)
        log("MNN", f"fold={i}", f"ep={epoch}/{epochs}", f"val_aupr={quality:.5f}", f"best_ep={best_ep}", f"{time.monotonic() - start:.1f}s")

    save_json(
        cp.with_suffix(".json"),
        dict(
            fold=i,
            seed=seed,
            epochs=epochs,
            best=best_ep,
            value=best,
            sha=sha(cp),
            seconds=time.monotonic() - start,
            design=sha(ROOT / "frozen.json"),
        ),
    )


def inference_fold(data, pool: torch.Tensor, i: int, mode: str, device: torch.device) -> None:
    """Run validation scale sweep (`mode='sweep'`) or sealed test & substitution controls (`mode='test'`)."""
    val = mode == "sweep"
    parts = getfold(i, test=not val)
    cp = MODEL / f"MNN_{i}.pt"
    if not cp.is_file() or not cp.with_suffix(".json").is_file():
        raise FileNotFoundError(f"Missing trained checkpoint for fold {i}: {cp}. Run `train` first.")

    meta = json.loads(cp.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["sha"] == sha(cp), f"Checkpoint SHA mismatch for {cp}"
    saved = torch.load(cp, map_location="cpu", weights_only=True)
    assert saved["split"] == sha(SPLIT / f"{i}.npz"), f"Split SHA mismatch for fold {i}"

    model = build(data, parts, device)
    model.load_state_dict(saved["model"])
    held = "val" if val else "test"
    score, c, s, mapping = scorer(
        model, parts, pool, held, model.make_chunks(data[2], parts[held], 1024), i, device
    )
    meta["mean_norm"] = s

    if val:
        assert abs(objective(parts, score(c["Full"] * s)) - meta["value"]) < 2e-4
        for a in ["Unit"] + ALPHAS:
            mult = 1.0 if a == "Unit" else float(a) * s
            save_scores(f"val_{a}", i, score(c["Full"] * mult), meta, val=True)
    else:
        perm = derangements(len(parts["test"]), i)
        np.savez_compressed(RES / f"mapping_{i}.npz", **mapping, permutations=perm)
        for name, emb in [
            ("Matched", s * c["Full"]),
            ("Unit", c["Full"]),
            ("Zero", c["Zero"]),
            ("Mean", s * c["Mean"]),
        ]:
            save_scores(name, i, score(emb), meta, val=False)
        for name, a in [("Permuted", s), ("PermutedUnit", 1.0)]:
            outputs = [score(c["Full"][r] * a) for r in perm]
            save_scores(name, i, {t: np.stack([x[t] for x in outputs]) for t in TASKS}, meta, val=False)

    log(mode, f"fold={i}", f"mean_train_ppi_l2={s:.4f}", "saved")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MNN-FEL on cold-start Tasks 2 & 3.")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["train", "sweep", "test", "all"],
        help="Execution stage (default: all).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=list(range(N_FOLDS)),
        choices=range(N_FOLDS),
        help="Fold indices to run (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: 'auto', 'cuda', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Training epochs per fold (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain folds even if models/MNN_<i>.json already exists.",
    )
    args = parser.parse_args()

    ensure_runtime_dirs()
    verify_contract()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ids, _ = tables()
    data = inputs(ids)
    pool = esm_vectors(data[2])
    dev_desc = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    log("Device:", dev_desc)

    stages = ["train", "sweep", "test"] if args.stage == "all" else [args.stage]
    for mode in stages:
        for i in args.folds:
            if mode == "train":
                if args.force or not (MODEL / f"MNN_{i}.json").is_file():
                    train_fold(data, pool, i, device, epochs=args.epochs)
                else:
                    log("Skipping already-trained fold", i, "(pass --force to retrain)")
            else:
                inference_fold(data, pool, i, mode, device)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
